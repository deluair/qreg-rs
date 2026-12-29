//! Dense numerical linear algebra, compensated reductions, and probability special functions.
//!
//! Implemented purely in base Rust (`std`) with strict IEEE-754 `f64` stability:
//! - Row-major dense [`Matrix`] with checked indexing, equilibration, and multiplication
//! - Cholesky (`L L^T`) with adaptive modified-Cholesky fallback ([`CholeskyFactor`])
//! - Diagonal-pivoted `P^T M P = L D L^T` factorization ([`LdltFactor`])
//! - Partial-pivoting `P A = L U` factorization ([`LuFactor`])
//! - Column-pivoted Householder QR factorization for OLS initialization and rank tests ([`QrFactor`])
//! - Symmetric Jacobi eigensolver ([`SymmetricEigen`])
//! - Kahan compensated summation, Welford online variance, log-sum-exp, and high-precision
//!   normal, Student-`t`, chi-squared, `F`, gamma, and incomplete beta special functions

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{QregError, QregResult};

/// Dense row-major matrix of `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Constructs a matrix from a flat row-major buffer after checking dimensions and finiteness.
    pub fn new(nrows: usize, ncols: usize, data: Vec<f64>) -> QregResult<Self> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or(QregError::InvalidParameter {
                name: "dimensions",
                reason: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        if data.len() != expected {
            return Err(QregError::DimensionMismatch {
                context: "Matrix::new",
                expected,
                got: data.len(),
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "Matrix::new",
                    index: idx,
                });
            }
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Constructs a zero-filled `nrows x ncols` matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> QregResult<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or(QregError::InvalidParameter {
                name: "dimensions",
                reason: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Constructs a `dim x dim` identity matrix.
    pub fn identity(dim: usize) -> QregResult<Self> {
        let mut m = Self::zeros(dim, dim)?;
        for i in 0..dim {
            m.set(i, i, 1.0)?;
        }
        Ok(m)
    }

    /// Returns the number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns a read-only view of the underlying row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable view of the underlying row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Constructs a matrix from a flat row-major buffer already verified to be finite and
    /// correctly sized (internal zero-overhead fast path, zero `unsafe`).
    #[inline]
    pub(crate) fn from_raw_trusted(nrows: usize, ncols: usize, data: Vec<f64>) -> Self {
        debug_assert_eq!(data.len(), nrows * ncols);
        Self { nrows, ncols, data }
    }

    /// Consumes the matrix and returns its flat row-major backing buffer for reuse.
    #[inline]
    pub(crate) fn into_data(self) -> Vec<f64> {
        self.data
    }

    /// Returns element `(row, col)`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Option<f64> {
        if row < self.nrows && col < self.ncols {
            self.data.get(row * self.ncols + col).copied()
        } else {
            None
        }
    }

    /// Sets element `(row, col)` to `val`, checking bounds and finiteness.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, val: f64) -> QregResult<()> {
        if row >= self.nrows || col >= self.ncols {
            return Err(QregError::DimensionMismatch {
                context: "Matrix::set",
                expected: self.nrows * self.ncols,
                got: row.saturating_mul(self.ncols).saturating_add(col),
            });
        }
        if !val.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "Matrix::set",
                index: row * self.ncols + col,
            });
        }
        if let Some(slot) = self.data.get_mut(row * self.ncols + col) {
            *slot = val;
            Ok(())
        } else {
            Err(QregError::DimensionMismatch {
                context: "Matrix::set",
                expected: self.data.len(),
                got: row * self.ncols + col,
            })
        }
    }

    /// Returns a contiguous slice for `row`, or `None` if out of bounds.
    #[inline]
    pub fn row(&self, row: usize) -> Option<&[f64]> {
        if row < self.nrows {
            let start = row * self.ncols;
            self.data.get(start..start + self.ncols)
        } else {
            None
        }
    }

    /// Returns a mutable slice for `row`, or `None` if out of bounds.
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> Option<&mut [f64]> {
        if row < self.nrows {
            let start = row * self.ncols;
            self.data.get_mut(start..start + self.ncols)
        } else {
            None
        }
    }

    /// Extracts column `col` as an owned vector of length `nrows`.
    pub fn col_vec(&self, col: usize) -> QregResult<Vec<f64>> {
        if col >= self.ncols {
            return Err(QregError::DimensionMismatch {
                context: "Matrix::col_vec",
                expected: self.ncols,
                got: col,
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            if let Some(v) = self.get(r, col) {
                out.push(v);
            }
        }
        Ok(out)
    }

    /// Computes the transpose `self^T`.
    pub fn transpose(&self) -> QregResult<Self> {
        let mut out = Self::zeros(self.ncols, self.nrows)?;
        for r in 0..self.nrows {
            if let Some(row_slice) = self.row(r) {
                for (c, &val) in row_slice.iter().enumerate() {
                    out.set(c, r, val)?;
                }
            }
        }
        Ok(out)
    }

    /// Computes dense matrix product `self * rhs` with cache blocking for larger matrices.
    pub fn mat_mul(&self, rhs: &Self) -> QregResult<Self> {
        if self.ncols != rhs.nrows {
            return Err(QregError::DimensionMismatch {
                context: "Matrix::mat_mul",
                expected: self.ncols,
                got: rhs.nrows,
            });
        }
        let m = self.nrows;
        let k = self.ncols;
        let n = rhs.ncols;
        let mut out = vec![0.0_f64; m * n];
        if m.saturating_mul(k).saturating_mul(n) >= 4096 {
            const BLOCK_I: usize = 32;
            const BLOCK_T: usize = 32;
            const BLOCK_J: usize = 64;
            let mut ii = 0_usize;
            while ii < m {
                let i_end = (ii + BLOCK_I).min(m);
                let mut tt = 0_usize;
                while tt < k {
                    let t_end = (tt + BLOCK_T).min(k);
                    let mut jj = 0_usize;
                    while jj < n {
                        let j_end = (jj + BLOCK_J).min(n);
                        for i in ii..i_end {
                            let a_off = i * k;
                            let c_off = i * n;
                            for t in tt..t_end {
                                let a_it = self.data[a_off + t];
                                if a_it == 0.0 {
                                    continue;
                                }
                                let b_row = &rhs.data[t * n + jj..t * n + j_end];
                                let c_row = &mut out[c_off + jj..c_off + j_end];
                                let (b_ch, b_rem) = b_row.as_chunks::<4>();
                                let (c_ch, c_rem) = c_row.as_chunks_mut::<4>();
                                for (cb, cc) in b_ch.iter().zip(c_ch.iter_mut()) {
                                    cc[0] += a_it * cb[0];
                                    cc[1] += a_it * cb[1];
                                    cc[2] += a_it * cb[2];
                                    cc[3] += a_it * cb[3];
                                }
                                for (&bv, cv) in b_rem.iter().zip(c_rem.iter_mut()) {
                                    *cv += a_it * bv;
                                }
                            }
                        }
                        jj = j_end;
                    }
                    tt = t_end;
                }
                ii = i_end;
            }
        } else {
            for i in 0..m {
                let a_row = &self.data[i * k..(i + 1) * k];
                let c_row = &mut out[i * n..(i + 1) * n];
                for (t, &a_it) in a_row.iter().enumerate() {
                    if a_it == 0.0 {
                        continue;
                    }
                    let b_row = &rhs.data[t * n..(t + 1) * n];
                    for j in 0..n {
                        c_row[j] += a_it * b_row[j];
                    }
                }
            }
        }
        Self::new(m, n, out)
    }

    /// Extracts a subset of rows given by `indices`, returning a new `indices.len() x ncols` matrix.
    pub fn select_rows(&self, indices: &[usize]) -> QregResult<Self> {
        let mut data = Vec::with_capacity(indices.len() * self.ncols);
        for &r in indices {
            let row = self.row(r).ok_or(QregError::DimensionMismatch {
                context: "Matrix::select_rows",
                expected: self.nrows,
                got: r,
            })?;
            data.extend_from_slice(row);
        }
        Self::new(indices.len(), self.ncols, data)
    }
}

/// Column equilibration result `X_eq = X * diag(scales)^{-1}`.
#[derive(Debug, Clone, PartialEq)]
pub struct EquilibratedMatrix {
    /// Column-equilibrated design matrix.
    pub matrix: Matrix,
    /// Positive column scale factors `c_j` used to map back via `beta_j = beta_eq_j / c_j`.
    pub scales: Vec<f64>,
}

/// Lower-triangular Cholesky factor `L` such that `M + shift * I = L L^T`.
#[derive(Debug, Clone, PartialEq)]
pub struct CholeskyFactor {
    /// Lower-triangular matrix `L` (`p x p`).
    pub lower: Matrix,
    /// Diagonal Tikhonov shift applied during modified Cholesky (`0.0` if exact SPD).
    pub diagonal_shift: f64,
}

impl CholeskyFactor {
    /// Factors a symmetric positive definite matrix `m`, optionally applying an adaptive
    /// diagonal shift if near-singular near the interior-point boundary.
    pub fn decompose(m: &Matrix, allow_shift: bool) -> QregResult<Self> {
        let p = m.nrows();
        if p == 0 || m.ncols() != p {
            return Err(QregError::DimensionMismatch {
                context: "CholeskyFactor::decompose (square matrix)",
                expected: p.max(1),
                got: m.ncols(),
            });
        }

        let mut max_diag = 0.0_f64;
        let mut inf_norm = 0.0_f64;
        let m_slice = m.as_slice();
        for i in 0..p {
            let d = m_slice[i * p + i].abs();
            if d > max_diag {
                max_diag = d;
            }
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                row_sum += m_slice[i * p + j].abs();
            }
            if row_sum > inf_norm {
                inf_norm = row_sum;
            }
        }
        let scale = max_diag.max(inf_norm);
        if scale == 0.0 {
            return Err(QregError::SingularMatrix {
                context: "CholeskyFactor::decompose (zero matrix)",
            });
        }

        let pivot_tol = 1e-15;
        if let Some(lower) = try_cholesky(m_slice, p, 0.0, 0.0, pivot_tol) {
            return Ok(Self {
                lower: Matrix::new(p, p, lower)?,
                diagonal_shift: 0.0,
            });
        }

        if !allow_shift {
            return Err(QregError::SingularMatrix {
                context: "CholeskyFactor::decompose",
            });
        }

        let floor_scale = 1e-12 * max_diag.max(scale).max(1e-12);
        let mut rel_shift = 1e-12_f64;
        for _ in 0..=9 {
            if let Some(lower) = try_cholesky(
                m_slice,
                p,
                rel_shift,
                rel_shift * floor_scale,
                pivot_tol * 0.1,
            ) {
                return Ok(Self {
                    lower: Matrix::new(p, p, lower)?,
                    diagonal_shift: rel_shift * max_diag.max(scale),
                });
            }
            rel_shift *= 10.0;
        }

        Err(QregError::SingularMatrix {
            context: "CholeskyFactor::decompose (modified shift exhausted)",
        })
    }

    /// Solves `(L L^T) x = b` via forward and backward triangular substitution.
    pub fn solve(&self, b: &[f64]) -> QregResult<Vec<f64>> {
        let p = self.lower.nrows();
        if b.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "CholeskyFactor::solve",
                expected: p,
                got: b.len(),
            });
        }
        let mut y = vec![0.0_f64; p];
        let mut x = vec![0.0_f64; p];
        cholesky_solve_raw(self.lower.as_slice(), p, b, &mut y, &mut x)?;
        Ok(x)
    }

    /// Computes the explicit inverse `(L L^T)^{-1}` via columnwise solves.
    pub fn inverse(&self) -> QregResult<Matrix> {
        let p = self.lower.nrows();
        let mut inv = vec![0.0_f64; p * p];
        let mut rhs = vec![0.0_f64; p];
        let mut y_buf = vec![0.0_f64; p];
        let mut col = vec![0.0_f64; p];
        for j in 0..p {
            rhs[j] = 1.0;
            cholesky_solve_raw(self.lower.as_slice(), p, &rhs, &mut y_buf, &mut col)?;
            rhs[j] = 0.0;
            for i in 0..p {
                inv[i * p + j] = col[i];
            }
        }
        // Symmetrize to remove sub-ulp rounding asymmetry
        for i in 0..p {
            for j in (i + 1)..p {
                let avg = 0.5 * (inv[i * p + j] + inv[j * p + i]);
                inv[i * p + j] = avg;
                inv[j * p + i] = avg;
            }
        }
        Matrix::new(p, p, inv)
    }
}

/// Zero-allocation in-place Cholesky decomposition writing lower-triangular `L` into `l_out` (`p * p`).
/// Returns `(diagonal_shift, min_diag_l, max_diag_l)`.
pub(crate) fn cholesky_decompose_in_place(
    m_slice: &[f64],
    p: usize,
    allow_shift: bool,
    l_out: &mut [f64],
) -> QregResult<(f64, f64, f64)> {
    let mut max_diag = 0.0_f64;
    let mut inf_norm = 0.0_f64;
    for i in 0..p {
        let d = m_slice[i * p + i].abs();
        if d > max_diag {
            max_diag = d;
        }
        let mut row_sum = 0.0_f64;
        for j in 0..p {
            row_sum += m_slice[i * p + j].abs();
        }
        if row_sum > inf_norm {
            inf_norm = row_sum;
        }
    }
    let scale = max_diag.max(inf_norm);
    if scale == 0.0 {
        return Err(QregError::SingularMatrix {
            context: "CholeskyFactor::decompose (zero matrix)",
        });
    }

    let pivot_tol = 1e-15;
    if let Some((min_d, max_d)) = try_cholesky_into(m_slice, p, 0.0, 0.0, pivot_tol, l_out) {
        return Ok((0.0, min_d, max_d));
    }

    if !allow_shift {
        return Err(QregError::SingularMatrix {
            context: "CholeskyFactor::decompose",
        });
    }

    let floor_scale = 1e-12 * max_diag.max(scale).max(1e-12);
    let mut rel_shift = 1e-12_f64;
    for _ in 0..=9 {
        if let Some((min_d, max_d)) = try_cholesky_into(
            m_slice,
            p,
            rel_shift,
            rel_shift * floor_scale,
            pivot_tol * 0.1,
            l_out,
        ) {
            return Ok((rel_shift * max_diag.max(scale), min_d, max_d));
        }
        rel_shift *= 10.0;
    }

    Err(QregError::SingularMatrix {
        context: "CholeskyFactor::decompose (modified shift exhausted)",
    })
}

/// Zero-allocation forward/backward Cholesky triangular solve `(L L^T) x_out = b`.
pub(crate) fn cholesky_solve_raw(
    l: &[f64],
    p: usize,
    b: &[f64],
    y_buf: &mut [f64],
    x_out: &mut [f64],
) -> QregResult<()> {
    for i in 0..p {
        let row_off = i * p;
        let sum = b[i] - dot_unrolled4(&l[row_off..row_off + i], &y_buf[..i]);
        let diag = l[row_off + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(QregError::SingularMatrix {
                context: "CholeskyFactor::solve (forward)",
            });
        }
        y_buf[i] = sum / diag;
    }

    for i in (0..p).rev() {
        let mut sum = y_buf[i];
        for j in (i + 1)..p {
            sum -= l[j * p + i] * x_out[j];
        }
        let diag = l[i * p + i];
        let xi = sum / diag;
        if !xi.is_finite() {
            return Err(QregError::SingularMatrix {
                context: "CholeskyFactor::solve (backward)",
            });
        }
        x_out[i] = xi;
    }
    Ok(())
}

fn try_cholesky_into(
    m: &[f64],
    p: usize,
    rel_shift: f64,
    abs_floor: f64,
    rel_pivot_tol: f64,
    l: &mut [f64],
) -> Option<(f64, f64)> {
    l[..p * p].fill(0.0);
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        let raw_diag = m[i * p + i];
        let shifted_diag = if rel_shift > 0.0 {
            raw_diag + rel_shift * raw_diag.abs() + abs_floor
        } else {
            raw_diag
        };
        if !shifted_diag.is_finite() || shifted_diag <= 0.0 {
            return None;
        }
        let row_tol = (rel_pivot_tol * shifted_diag).max(f64::MIN_POSITIVE);
        for j in 0..=i {
            let mut sum = if i == j {
                shifted_diag
            } else {
                0.5 * (m[i * p + j] + m[j * p + i])
            };
            let i_off = i * p;
            let j_off = j * p;
            sum -= dot_unrolled4(&l[i_off..i_off + j], &l[j_off..j_off + j]);
            if i == j {
                if !sum.is_finite() || sum <= row_tol {
                    return None;
                }
                let d = sum.sqrt();
                if d < min_diag {
                    min_diag = d;
                }
                if d > max_diag {
                    max_diag = d;
                }
                l[i_off + i] = d;
            } else {
                let val = sum / l[j_off + j];
                if !val.is_finite() {
                    return None;
                }
                l[i_off + j] = val;
            }
        }
    }
    Some((min_diag, max_diag))
}

fn try_cholesky(
    m: &[f64],
    p: usize,
    rel_shift: f64,
    abs_floor: f64,
    rel_pivot_tol: f64,
) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; p * p];
    try_cholesky_into(m, p, rel_shift, abs_floor, rel_pivot_tol, &mut l)?;
    Some(l)
}

/// Symmetric diagonal-pivoted `P^T M P = L D L^T` factorization for ill-conditioned normal equations.
#[derive(Debug, Clone, PartialEq)]
pub struct LdltFactor {
    /// Unit lower-triangular factor `L` (`p x p`).
    pub lower: Matrix,
    /// Diagonal entries `D` (length `p`).
    pub diag: Vec<f64>,
    /// Pivot permutation `P` mapping permuted index to original index.
    pub perm: Vec<usize>,
    /// Estimated numerical rank.
    pub rank: usize,
}

impl LdltFactor {
    /// Computes the diagonal-pivoted `P^T M P = L D L^T` factorization of symmetric matrix `m`.
    pub fn decompose(m: &Matrix) -> QregResult<Self> {
        let p = m.nrows();
        if p == 0 || m.ncols() != p {
            return Err(QregError::DimensionMismatch {
                context: "LdltFactor::decompose (square matrix)",
                expected: p.max(1),
                got: m.ncols(),
            });
        }
        let mut a = vec![0.0_f64; p * p];
        let ms = m.as_slice();
        let mut row_scales = vec![0.0_f64; p];
        for i in 0..p {
            let mut rmax = 0.0_f64;
            for j in 0..p {
                let v = 0.5 * (ms[i * p + j] + ms[j * p + i]);
                a[i * p + j] = v;
                if v.abs() > rmax {
                    rmax = v.abs();
                }
            }
            row_scales[i] = rmax;
        }
        let mut perm: Vec<usize> = (0..p).collect();
        let mut lower = vec![0.0_f64; p * p];
        let mut diag = vec![0.0_f64; p];
        let mut rank = 0_usize;

        for k in 0..p {
            // Find largest remaining relative diagonal pivot
            let mut piv = k;
            let mut piv_score = if row_scales[k] > 0.0 {
                a[k * p + k].abs() / row_scales[k]
            } else {
                a[k * p + k].abs()
            };
            for j in (k + 1)..p {
                let score = if row_scales[j] > 0.0 {
                    a[j * p + j].abs() / row_scales[j]
                } else {
                    a[j * p + j].abs()
                };
                if score > piv_score {
                    piv_score = score;
                    piv = j;
                }
            }
            if piv != k {
                perm.swap(k, piv);
                row_scales.swap(k, piv);
                // Swap rows k and piv in a (full width) and columns k and piv in a
                for j in 0..p {
                    a.swap(k * p + j, piv * p + j);
                }
                for i in 0..p {
                    a.swap(i * p + k, i * p + piv);
                }
                // Swap already computed rows of L (cols 0..k)
                for j in 0..k {
                    lower.swap(k * p + j, piv * p + j);
                }
            }

            lower[k * p + k] = 1.0;
            let d_kk = a[k * p + k];
            let tol = (p as f64).max(1.0) * f64::EPSILON * row_scales[k].max(1e-300);
            if !d_kk.is_finite() || d_kk.abs() <= tol {
                diag[k] = 0.0;
                continue;
            }
            diag[k] = d_kk;
            rank += 1;

            for i in (k + 1)..p {
                lower[i * p + k] = a[i * p + k] / d_kk;
            }
            for i in (k + 1)..p {
                let l_ik = lower[i * p + k];
                let factor = l_ik * d_kk;
                for j in (k + 1)..=i {
                    let updated = a[i * p + j] - factor * lower[j * p + k];
                    a[i * p + j] = updated;
                    a[j * p + i] = updated;
                }
            }
        }

        Ok(Self {
            lower: Matrix::new(p, p, lower)?,
            diag,
            perm,
            rank,
        })
    }

    /// Solves `M x = b` using the cached `P^T M P = L D L^T` factors.
    pub fn solve(&self, b: &[f64]) -> QregResult<Vec<f64>> {
        let p = self.lower.nrows();
        if b.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "LdltFactor::solve",
                expected: p,
                got: b.len(),
            });
        }
        if self.rank < p {
            return Err(QregError::SingularMatrix {
                context: "LdltFactor::solve (rank deficient)",
            });
        }
        let l = self.lower.as_slice();
        let mut y = vec![0.0_f64; p];
        for i in 0..p {
            let mut sum = b[self.perm[i]];
            let row_off = i * p;
            for j in 0..i {
                sum -= l[row_off + j] * y[j];
            }
            y[i] = sum;
        }
        let mut z = vec![0.0_f64; p];
        for i in 0..p {
            let d = self.diag[i];
            if d == 0.0 || !d.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "LdltFactor::solve (zero pivot)",
                });
            }
            z[i] = y[i] / d;
        }
        let mut w = vec![0.0_f64; p];
        for i in (0..p).rev() {
            let mut sum = z[i];
            for j in (i + 1)..p {
                sum -= l[j * p + i] * w[j];
            }
            if !sum.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "LdltFactor::solve (non-finite backsolve)",
                });
            }
            w[i] = sum;
        }
        let mut x = vec![0.0_f64; p];
        for i in 0..p {
            x[self.perm[i]] = w[i];
        }
        Ok(x)
    }

    /// Computes the explicit inverse `M^{-1}` via columnwise solves.
    pub fn inverse(&self) -> QregResult<Matrix> {
        let p = self.lower.nrows();
        let mut inv = vec![0.0_f64; p * p];
        let mut rhs = vec![0.0_f64; p];
        for j in 0..p {
            rhs[j] = 1.0;
            let col = self.solve(&rhs)?;
            rhs[j] = 0.0;
            for i in 0..p {
                inv[i * p + j] = col[i];
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                let avg = 0.5 * (inv[i * p + j] + inv[j * p + i]);
                inv[i * p + j] = avg;
                inv[j * p + i] = avg;
            }
        }
        Matrix::new(p, p, inv)
    }
}

/// Partial-pivoting LU factorization `P A = L U` for general square matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct LuFactor {
    /// Combined `L` (strictly lower, implicit unit diagonal) and `U` (upper) storage (`p x p`).
    pub lu: Matrix,
    /// Row pivot permutation mapping permuted row to original row.
    pub perm: Vec<usize>,
    /// Parity of row swaps (`+1.0` or `-1.0`) for determinant computation.
    pub sign: f64,
}

impl LuFactor {
    /// Computes partial-pivoting LU factorization of square matrix `a`.
    pub fn decompose(a: &Matrix) -> QregResult<Self> {
        let p = a.nrows();
        if p == 0 || a.ncols() != p {
            return Err(QregError::DimensionMismatch {
                context: "LuFactor::decompose (square matrix)",
                expected: p.max(1),
                got: a.ncols(),
            });
        }
        let mut lu = a.as_slice().to_vec();
        let mut perm: Vec<usize> = (0..p).collect();
        let mut sign = 1.0_f64;

        let mut max_entry = 0.0_f64;
        for &v in &lu {
            if v.abs() > max_entry {
                max_entry = v.abs();
            }
        }
        let tol = (p as f64) * f64::EPSILON * max_entry.max(1e-30);

        for k in 0..p {
            let mut piv = k;
            let mut piv_val = lu[k * p + k].abs();
            for i in (k + 1)..p {
                let v = lu[i * p + k].abs();
                if v > piv_val {
                    piv_val = v;
                    piv = i;
                }
            }
            if piv_val <= tol || !piv_val.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "LuFactor::decompose",
                });
            }
            if piv != k {
                perm.swap(k, piv);
                sign = -sign;
                for j in 0..p {
                    lu.swap(k * p + j, piv * p + j);
                }
            }
            let pivot = lu[k * p + k];
            for i in (k + 1)..p {
                let mult = lu[i * p + k] / pivot;
                lu[i * p + k] = mult;
                for j in (k + 1)..p {
                    lu[i * p + j] -= mult * lu[k * p + j];
                }
            }
        }
        Ok(Self {
            lu: Matrix::new(p, p, lu)?,
            perm,
            sign,
        })
    }

    /// Solves `A x = b` using the cached LU factors.
    pub fn solve(&self, b: &[f64]) -> QregResult<Vec<f64>> {
        let p = self.lu.nrows();
        if b.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "LuFactor::solve",
                expected: p,
                got: b.len(),
            });
        }
        let lu = self.lu.as_slice();
        let mut y = vec![0.0_f64; p];
        for i in 0..p {
            let mut sum = b[self.perm[i]];
            for j in 0..i {
                sum -= lu[i * p + j] * y[j];
            }
            y[i] = sum;
        }
        let mut x = vec![0.0_f64; p];
        for i in (0..p).rev() {
            let mut sum = y[i];
            for j in (i + 1)..p {
                sum -= lu[i * p + j] * x[j];
            }
            let diag = lu[i * p + i];
            let xi = sum / diag;
            if !xi.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "LuFactor::solve",
                });
            }
            x[i] = xi;
        }
        Ok(x)
    }

    /// Computes the determinant `det(A)`.
    pub fn determinant(&self) -> f64 {
        let p = self.lu.nrows();
        let lu = self.lu.as_slice();
        let mut det = self.sign;
        for i in 0..p {
            det *= lu[i * p + i];
        }
        det
    }

    /// Computes the explicit matrix inverse `A^{-1}` via columnwise LU solves.
    pub fn inverse(&self) -> QregResult<Matrix> {
        let p = self.lu.nrows();
        let mut inv = vec![0.0_f64; p * p];
        let mut rhs = vec![0.0_f64; p];
        for j in 0..p {
            rhs[j] = 1.0;
            let col = self.solve(&rhs)?;
            rhs[j] = 0.0;
            for i in 0..p {
                inv[i * p + j] = col[i];
            }
        }
        Matrix::new(p, p, inv)
    }
}

/// Compressed Sparse Row (CSR) matrix for fast sparse design operations (`y = A x`, `z = A^T y`).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Constructs a validated `nrows x ncols` CSR matrix.
    pub fn new(
        nrows: usize,
        ncols: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> QregResult<Self> {
        if row_ptr.len() != nrows + 1 {
            return Err(QregError::DimensionMismatch {
                context: "CsrMatrix::new (row_ptr vs nrows + 1)",
                expected: nrows + 1,
                got: row_ptr.len(),
            });
        }
        if col_idx.len() != values.len() {
            return Err(QregError::DimensionMismatch {
                context: "CsrMatrix::new (col_idx vs values)",
                expected: values.len(),
                got: col_idx.len(),
            });
        }
        if row_ptr[0] != 0 || row_ptr[nrows] != values.len() {
            return Err(QregError::InvalidParameter {
                name: "row_ptr",
                reason: "CSR row_ptr must start at 0 and end at nnz".to_string(),
            });
        }
        for r in 0..nrows {
            if row_ptr[r] > row_ptr[r + 1] {
                return Err(QregError::InvalidParameter {
                    name: "row_ptr",
                    reason: format!("CSR row_ptr is not non-decreasing at row {r}"),
                });
            }
        }
        for (k, (&c, &v)) in col_idx.iter().zip(values.iter()).enumerate() {
            if c >= ncols {
                return Err(QregError::DimensionMismatch {
                    context: "CsrMatrix::new (col_idx out of bounds)",
                    expected: ncols,
                    got: c,
                });
            }
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "CsrMatrix::new",
                    index: k,
                });
            }
        }
        Ok(Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Converts a dense [`Matrix`] into CSR format by retaining entries with `|A_{ij}| > drop_tol`.
    pub fn from_dense(dense: &Matrix, drop_tol: f64) -> QregResult<Self> {
        let nrows = dense.nrows();
        let ncols = dense.ncols();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        let sl = dense.as_slice();
        for i in 0..nrows {
            let row = &sl[i * ncols..(i + 1) * ncols];
            for (j, &v) in row.iter().enumerate() {
                if v.abs() > drop_tol {
                    col_idx.push(j);
                    values.push(v);
                }
            }
            row_ptr.push(values.len());
        }
        Self::new(nrows, ncols, row_ptr, col_idx, values)
    }

    /// Number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored non-zero elements.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Computes sparse matrix-vector product `y = A x` using Kahan summation per row.
    pub fn mat_vec(&self, x: &[f64]) -> QregResult<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(QregError::DimensionMismatch {
                context: "CsrMatrix::mat_vec",
                expected: self.ncols,
                got: x.len(),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let term = self.values[idx] * x[self.col_idx[idx]];
                let y = term - comp;
                let t = sum + y;
                comp = (t - sum) - y;
                sum = t;
            }
            out.push(sum);
        }
        Ok(out)
    }

    /// Computes sparse transpose matrix-vector product `z = A^T y` using Kahan compensation.
    pub fn transpose_mat_vec(&self, y: &[f64]) -> QregResult<Vec<f64>> {
        if y.len() != self.nrows {
            return Err(QregError::DimensionMismatch {
                context: "CsrMatrix::transpose_mat_vec",
                expected: self.nrows,
                got: y.len(),
            });
        }
        let mut sums = vec![0.0_f64; self.ncols];
        let mut comps = vec![0.0_f64; self.ncols];
        for (r, &yr) in y.iter().enumerate() {
            if yr == 0.0 {
                continue;
            }
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let c = self.col_idx[idx];
                let term = self.values[idx] * yr;
                let adj = term - comps[c];
                let t = sums[c] + adj;
                comps[c] = (t - sums[c]) - adj;
                sums[c] = t;
            }
        }
        Ok(sums)
    }
}

/// Shared core column-pivoted Householder QR kernel operating directly in contiguous
/// column-major storage (`p * n`). Returns `(cols, r_tri, taus, col_perm, rank)`.
fn qr_decompose_col_major(
    src: &[f64],
    n: usize,
    p: usize,
    col_buf: Option<&mut Vec<f64>>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>, usize) {
    let mut cols = match col_buf {
        Some(buf) => {
            let mut v = std::mem::take(buf);
            v.resize(p * n, 0.0);
            v
        }
        None => vec![0.0_f64; p * n],
    };
    for i in 0..n {
        let row = &src[i * p..(i + 1) * p];
        for (j, &val) in row.iter().enumerate() {
            cols[j * n + i] = val;
        }
    }

    let mut col_perm: Vec<usize> = (0..p).collect();
    let mut taus = vec![0.0_f64; p];

    for k in 0..p {
        let mut piv = k;
        let mut max_norm = -1.0_f64;
        for j in k..p {
            let col_tail = &cols[j * n + k..(j + 1) * n];
            let ns = dot_self_unrolled4(col_tail);
            let col_norm = if ns > 1e-200 && ns < 1e200 {
                ns.sqrt()
            } else {
                norm2(col_tail)
            };
            if col_norm > max_norm {
                max_norm = col_norm;
                piv = j;
            }
        }

        if piv != k {
            col_perm.swap(k, piv);
            let (lo, hi) = if k < piv { (k, piv) } else { (piv, k) };
            let (left, right) = cols.split_at_mut(hi * n);
            left[lo * n..(lo + 1) * n].swap_with_slice(&mut right[..n]);
        }

        let k_start = k * n;
        let col_k_tail = &cols[k_start + k..k_start + n];
        let mut max_abs = 0.0_f64;
        for &v in col_k_tail {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            taus[k] = 0.0;
            continue;
        }

        let norm = if max_abs > 1e-120 && max_abs < 1e120 {
            dot_self_unrolled4(col_k_tail).sqrt()
        } else {
            let inv_max = 1.0 / max_abs;
            let mut ss0 = 0.0_f64;
            let mut ss1 = 0.0_f64;
            let mut ss2 = 0.0_f64;
            let mut ss3 = 0.0_f64;
            let (chunks, rem) = col_k_tail.as_chunks::<4>();
            for ch in chunks {
                let s0 = ch[0] * inv_max;
                let s1 = ch[1] * inv_max;
                let s2 = ch[2] * inv_max;
                let s3 = ch[3] * inv_max;
                ss0 += s0 * s0;
                ss1 += s1 * s1;
                ss2 += s2 * s2;
                ss3 += s3 * s3;
            }
            let mut ss = (ss0 + ss1) + (ss2 + ss3);
            for &v in rem {
                let s = v * inv_max;
                ss += s * s;
            }
            max_abs * ss.sqrt()
        };

        let x0 = cols[k_start + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let tau = (alpha - x0) / alpha;

        cols[k_start + k] = alpha;
        taus[k] = tau;
        let inv_v0 = 1.0 / v0;
        for v in &mut cols[k_start + k + 1..k_start + n] {
            *v *= inv_v0;
        }

        if k + 1 < p {
            let (first_part, rem_cols) = cols.split_at_mut((k + 1) * n);
            let v_tail = &first_part[k_start + k + 1..k_start + n];
            for j_off in 0..(p - k - 1) {
                let col_j = &mut rem_cols[j_off * n..(j_off + 1) * n];
                let dot = col_j[k] + dot_unrolled4(v_tail, &col_j[k + 1..n]);
                let s = tau * dot;
                col_j[k] -= s;
                axpy_unrolled4(-s, v_tail, &mut col_j[k + 1..n]);
            }
        }
    }

    let r00 = cols[0].abs();
    let tol = (n.max(p) as f64) * f64::EPSILON * r00;
    let mut rank = 0_usize;
    if r00 > 0.0 {
        for k in 0..p {
            if cols[k * n + k].abs() > tol {
                rank += 1;
            }
        }
    }

    let mut r_tri = vec![0.0_f64; p * p];
    for j in 0..p {
        let col = &cols[j * n..(j + 1) * n];
        for i in 0..=j {
            r_tri[i * p + j] = col[i];
        }
    }

    (cols, r_tri, taus, col_perm, rank)
}

/// Compact internal column-pivoted Householder QR factor that stores only the `p x p` upper
/// triangle `R` instead of duplicating the full `n x p` matrix in row-major order.
#[derive(Debug, Clone)]
pub(crate) struct CompactQr {
    nrows: usize,
    ncols: usize,
    r_tri: Vec<f64>,
    householder_taus: Vec<f64>,
    col_perm: Vec<usize>,
    pub(crate) rank: usize,
    col_major: Vec<f64>,
}

impl CompactQr {
    pub(crate) fn decompose(x: &Matrix) -> QregResult<Self> {
        Self::decompose_slice(x.as_slice(), x.nrows(), x.ncols(), None)
    }

    pub(crate) fn decompose_slice(
        src: &[f64],
        n: usize,
        p: usize,
        col_buf: Option<&mut Vec<f64>>,
    ) -> QregResult<Self> {
        if p == 0 || n < p {
            return Err(QregError::InsufficientObservations { n, p });
        }
        let (col_major, r_tri, householder_taus, col_perm, rank) =
            qr_decompose_col_major(src, n, p, col_buf);
        Ok(Self {
            nrows: n,
            ncols: p,
            r_tri,
            householder_taus,
            col_perm,
            rank,
            col_major,
        })
    }

    pub(crate) fn solve_least_squares_into(
        &self,
        rhs: &mut [f64],
        z_buf: &mut [f64],
        beta_out: &mut [f64],
    ) -> QregResult<()> {
        let n = self.nrows;
        let p = self.ncols;
        if rhs.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "CompactQr::solve_least_squares",
                expected: n,
                got: rhs.len(),
            });
        }
        if self.rank < p {
            return Err(QregError::RankDeficient {
                context: "CompactQr::solve_least_squares",
                rank: self.rank,
                cols: p,
            });
        }
        for (idx, &v) in rhs.iter().enumerate() {
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "CompactQr::solve_least_squares (y)",
                    index: idx,
                });
            }
        }
        for k in 0..p {
            let tau = self.householder_taus[k];
            if tau == 0.0 {
                continue;
            }
            let v_tail = &self.col_major[k * n + k + 1..(k + 1) * n];
            let dot = rhs[k] + dot_unrolled4(v_tail, &rhs[k + 1..n]);
            let s = tau * dot;
            rhs[k] -= s;
            axpy_unrolled4(-s, v_tail, &mut rhs[k + 1..n]);
        }
        for i in (0..p).rev() {
            let mut sum = rhs[i];
            let row_off = i * p;
            for (j, &zj) in z_buf.iter().enumerate().take(p).skip(i + 1) {
                sum -= self.r_tri[row_off + j] * zj;
            }
            let diag = self.r_tri[row_off + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(QregError::RankDeficient {
                    context: "CompactQr::solve_least_squares",
                    rank: self.rank,
                    cols: p,
                });
            }
            z_buf[i] = sum / diag;
        }
        for k in 0..p {
            beta_out[self.col_perm[k]] = z_buf[k];
        }
        Ok(())
    }

    pub(crate) fn solve_least_squares(&self, y: &[f64]) -> QregResult<Vec<f64>> {
        let mut rhs = y.to_vec();
        let mut z = vec![0.0_f64; self.ncols];
        let mut beta = vec![0.0_f64; self.ncols];
        self.solve_least_squares_into(&mut rhs, &mut z, &mut beta)?;
        Ok(beta)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_weighted_gram_into(
        &self,
        scales: &[f64],
        rhs: &[f64],
        b_perm: &mut [f64],
        y: &mut [f64],
        z: &mut [f64],
        out: &mut [f64],
    ) -> QregResult<()> {
        let p = self.ncols;
        if rhs.len() != p || scales.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "solve_weighted_qr_gram",
                expected: p,
                got: rhs.len(),
            });
        }
        if self.rank < p {
            return Err(QregError::RankDeficient {
                context: "solve_weighted_qr_gram",
                rank: self.rank,
                cols: p,
            });
        }
        for (k, &col) in self.col_perm.iter().enumerate() {
            b_perm[k] = rhs[col] / scales[col];
        }
        for i in 0..p {
            let mut sum = b_perm[i];
            for (k, &yk) in y.iter().enumerate().take(i) {
                sum -= self.r_tri[k * p + i] * yk;
            }
            let diag = self.r_tri[i * p + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "solve_weighted_qr_gram (forward)",
                });
            }
            y[i] = sum / diag;
        }
        for i in (0..p).rev() {
            let mut sum = y[i];
            let row_off = i * p;
            for (k, &zk) in z.iter().enumerate().take(p).skip(i + 1) {
                sum -= self.r_tri[row_off + k] * zk;
            }
            let diag = self.r_tri[row_off + i];
            let zi = sum / diag;
            if !zi.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "solve_weighted_qr_gram (backward)",
                });
            }
            z[i] = zi;
        }
        for (&col, &zk) in self.col_perm.iter().zip(z.iter()) {
            out[col] = zk / scales[col];
        }
        Ok(())
    }

    /// Computes `(X^T X)^{-1} = P R^{-1} R^{-T} P^T` directly from the cached upper triangle `R`,
    /// avoiding a full `n x p` Gram matrix rebuild when `self.rank == p`.
    pub(crate) fn gram_inverse(&self) -> QregResult<Matrix> {
        let p = self.ncols;
        if self.rank < p {
            return Err(QregError::RankDeficient {
                context: "CompactQr::gram_inverse",
                rank: self.rank,
                cols: p,
            });
        }
        let mut r_inv = vec![0.0_f64; p * p];
        for j in 0..p {
            let diag_j = self.r_tri[j * p + j];
            if diag_j == 0.0 || !diag_j.is_finite() {
                return Err(QregError::SingularMatrix {
                    context: "CompactQr::gram_inverse",
                });
            }
            r_inv[j * p + j] = 1.0 / diag_j;
            for i in (0..j).rev() {
                let mut sum = 0.0_f64;
                let row_off = i * p;
                for k in (i + 1)..=j {
                    sum -= self.r_tri[row_off + k] * r_inv[k * p + j];
                }
                r_inv[row_off + j] = sum / self.r_tri[row_off + i];
            }
        }
        let mut inv = vec![0.0_f64; p * p];
        for a in 0..p {
            let orig_a = self.col_perm[a];
            for b in a..p {
                let orig_b = self.col_perm[b];
                let mut sum = 0.0_f64;
                for k in b..p {
                    sum += r_inv[a * p + k] * r_inv[b * p + k];
                }
                inv[orig_a * p + orig_b] = sum;
                inv[orig_b * p + orig_a] = sum;
            }
        }
        Matrix::new(p, p, inv)
    }
}

/// Column-pivoted Householder QR factorization `X P = Q R` for rank detection and OLS initialization.
#[derive(Debug, Clone, PartialEq)]
pub struct QrFactor {
    /// Matrix storing upper-triangular `R` and compact Householder reflector vectors.
    pub qr: Matrix,
    /// Householder scalar factors `tau_k`.
    pub householder_taus: Vec<f64>,
    /// Column permutation `P`.
    pub col_perm: Vec<usize>,
    /// Estimated numerical rank of `X`.
    pub rank: usize,
    /// Contiguous column-major copy (`p * n`) for unit-stride SIMD reflector application.
    col_major: Vec<f64>,
}

impl QrFactor {
    /// Computes column-pivoted Householder QR of `x` (`n x p`, `n >= p`) using contiguous
    /// column-major storage and 4x-unrolled SIMD inner products and AXPY updates.
    pub fn decompose(x: &Matrix) -> QregResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if p == 0 || n < p {
            return Err(QregError::InsufficientObservations { n, p });
        }

        let (cols, _r_tri, taus, col_perm, rank) = qr_decompose_col_major(x.as_slice(), n, p, None);

        // Populate row-major Matrix view
        let mut a = vec![0.0_f64; n * p];
        for j in 0..p {
            let col = &cols[j * n..(j + 1) * n];
            for i in 0..n {
                a[i * p + j] = col[i];
            }
        }

        Ok(Self {
            qr: Matrix {
                nrows: n,
                ncols: p,
                data: a,
            },
            householder_taus: taus,
            col_perm,
            rank,
            col_major: cols,
        })
    }

    /// Solves the linear least-squares problem `min_beta ||X beta - y||_2`.
    pub fn solve_least_squares(&self, y: &[f64]) -> QregResult<Vec<f64>> {
        let mut rhs = y.to_vec();
        self.solve_least_squares_in_place(&mut rhs)
    }

    /// Solves `min_beta ||X beta - y||_2` using `rhs` (`n`), `z_buf` (`p`), and `beta_out` (`p`)
    /// with zero heap allocation.
    pub(crate) fn solve_least_squares_into(
        &self,
        rhs: &mut [f64],
        z_buf: &mut [f64],
        beta_out: &mut [f64],
    ) -> QregResult<()> {
        let n = self.qr.nrows();
        let p = self.qr.ncols();
        if rhs.len() != n {
            return Err(QregError::DimensionMismatch {
                context: "QrFactor::solve_least_squares",
                expected: n,
                got: rhs.len(),
            });
        }
        if self.rank < p {
            return Err(QregError::RankDeficient {
                context: "QrFactor::solve_least_squares",
                rank: self.rank,
                cols: p,
            });
        }
        for (idx, &v) in rhs.iter().enumerate() {
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "QrFactor::solve_least_squares (y)",
                    index: idx,
                });
            }
        }

        // Apply Q^T to rhs using contiguous unit-stride reflector vectors
        for k in 0..p {
            let tau = self.householder_taus[k];
            if tau == 0.0 {
                continue;
            }
            let v_tail = &self.col_major[k * n + k + 1..(k + 1) * n];
            let dot = rhs[k] + dot_unrolled4(v_tail, &rhs[k + 1..n]);
            let s = tau * dot;
            rhs[k] -= s;
            axpy_unrolled4(-s, v_tail, &mut rhs[k + 1..n]);
        }

        // Back-substitute R z = rhs[0..p]
        let a = self.qr.as_slice();
        for i in (0..p).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..p {
                sum -= a[i * p + j] * z_buf[j];
            }
            let diag = a[i * p + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(QregError::RankDeficient {
                    context: "QrFactor::solve_least_squares",
                    rank: self.rank,
                    cols: p,
                });
            }
            z_buf[i] = sum / diag;
        }

        for k in 0..p {
            beta_out[self.col_perm[k]] = z_buf[k];
        }
        Ok(())
    }

    /// Solves `min_beta ||X beta - y||_2` using `rhs` (`n`-element buffer) in place as scratch.
    pub(crate) fn solve_least_squares_in_place(&self, rhs: &mut [f64]) -> QregResult<Vec<f64>> {
        let p = self.qr.ncols();
        let mut z = vec![0.0_f64; p];
        let mut beta = vec![0.0_f64; p];
        self.solve_least_squares_into(rhs, &mut z, &mut beta)?;
        Ok(beta)
    }
}

/// Eigendecomposition of a real symmetric `p x p` matrix `A = V diag(eigenvalues) V^T`
/// computed via cyclic Jacobi rotations.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Orthogonal eigenvector matrix `V` (`p x p`), whose `j`-th column corresponds to `eigenvalues[j]`.
    pub eigenvectors: Matrix,
}

impl SymmetricEigen {
    /// Computes all eigenvalues and eigenvectors of symmetric matrix `a` via Jacobi rotations.
    pub fn decompose(a: &Matrix) -> QregResult<Self> {
        let p = a.nrows();
        if p == 0 || a.ncols() != p {
            return Err(QregError::DimensionMismatch {
                context: "SymmetricEigen::decompose (square matrix)",
                expected: p.max(1),
                got: a.ncols(),
            });
        }
        let mut m = vec![0.0_f64; p * p];
        let as_sl = a.as_slice();
        for i in 0..p {
            for j in 0..p {
                m[i * p + j] = 0.5 * (as_sl[i * p + j] + as_sl[j * p + i]);
            }
        }
        let mut v = vec![0.0_f64; p * p];
        for i in 0..p {
            v[i * p + i] = 1.0;
        }

        let mut frob_sq = 0.0_f64;
        for &val in &m {
            frob_sq += val * val;
        }
        let off_tol = 1e-15 * frob_sq.sqrt().max(1e-300);

        let max_sweeps = 100 * p.max(1);
        for _ in 0..max_sweeps {
            let mut max_off = 0.0_f64;
            let mut p_idx = 0_usize;
            let mut q_idx = 0_usize;
            for i in 0..p {
                for j in (i + 1)..p {
                    let val = m[i * p + j].abs();
                    if val > max_off {
                        max_off = val;
                        p_idx = i;
                        q_idx = j;
                    }
                }
            }
            if max_off <= off_tol {
                break;
            }
            let app = m[p_idx * p + p_idx];
            let aqq = m[q_idx * p + q_idx];
            let apq = m[p_idx * p + q_idx];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau.abs() > 1e150 {
                0.5 / tau
            } else if tau >= 0.0 {
                1.0 / (tau + tau.hypot(1.0))
            } else {
                -1.0 / (-tau + tau.hypot(1.0))
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            m[p_idx * p + p_idx] = app - t * apq;
            m[q_idx * p + q_idx] = aqq + t * apq;
            m[p_idx * p + q_idx] = 0.0;
            m[q_idx * p + p_idx] = 0.0;

            for r in 0..p {
                if r == p_idx || r == q_idx {
                    continue;
                }
                let mrp = m[r * p + p_idx];
                let mrq = m[r * p + q_idx];
                let nrp = c * mrp - s * mrq;
                let nrq = s * mrp + c * mrq;
                m[r * p + p_idx] = nrp;
                m[p_idx * p + r] = nrp;
                m[r * p + q_idx] = nrq;
                m[q_idx * p + r] = nrq;
            }
            for r in 0..p {
                let vrp = v[r * p + p_idx];
                let vrq = v[r * p + q_idx];
                v[r * p + p_idx] = c * vrp - s * vrq;
                v[r * p + q_idx] = s * vrp + c * vrq;
            }
        }

        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&i, &j| m[j * p + j].total_cmp(&m[i * p + i]));

        let mut eigenvalues = Vec::with_capacity(p);
        let mut sorted_v = vec![0.0_f64; p * p];
        for (new_col, &old_col) in order.iter().enumerate() {
            eigenvalues.push(m[old_col * p + old_col]);
            for r in 0..p {
                sorted_v[r * p + new_col] = v[r * p + old_col];
            }
        }
        Ok(Self {
            eigenvalues,
            eigenvectors: Matrix::new(p, p, sorted_v)?,
        })
    }
}

/// 4x-unrolled inner product `a^T b` enabling LLVM NEON / AVX2 SIMD auto-vectorization.
#[inline]
pub(crate) fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in a_rem.iter().zip(b_rem.iter()) {
        acc += xa * xb;
    }
    acc
}

/// 4x-unrolled self dot product `v^T v` enabling LLVM NEON / AVX2 SIMD auto-vectorization.
#[inline]
pub(crate) fn dot_self_unrolled4(v: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (chunks, rem) = v.as_chunks::<4>();
    for ch in chunks {
        s0 += ch[0] * ch[0];
        s1 += ch[1] * ch[1];
        s2 += ch[2] * ch[2];
        s3 += ch[3] * ch[3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for &x in rem {
        acc += x * x;
    }
    acc
}

/// 4x-unrolled vector AXPY `y += alpha * x` enabling LLVM NEON / AVX2 SIMD auto-vectorization.
#[inline]
pub(crate) fn axpy_unrolled4(alpha: f64, x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());
    if alpha == 0.0 {
        return;
    }
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    for (cx, cy) in x_chunks.iter().zip(y_chunks.iter_mut()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (&xv, yv) in x_rem.iter().zip(y_rem.iter_mut()) {
        *yv += alpha * xv;
    }
}

/// Zero-allocation dense matrix-vector product `out = X * beta` with 4-row x 4-col SIMD unrolling.
pub(crate) fn mat_vec_into(x_data: &[f64], n: usize, p: usize, beta: &[f64], out: &mut [f64]) {
    let n4 = (n / 4) * 4;
    let mut i = 0_usize;
    while i < n4 {
        let base = i * p;
        let r0 = &x_data[base..base + p];
        let r1 = &x_data[base + p..base + 2 * p];
        let r2 = &x_data[base + 2 * p..base + 3 * p];
        let r3 = &x_data[base + 3 * p..base + 4 * p];

        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;

        let p4 = (p / 4) * 4;
        let mut j = 0_usize;
        while j < p4 {
            let b0 = beta[j];
            let b1 = beta[j + 1];
            let b2 = beta[j + 2];
            let b3 = beta[j + 3];
            s0 += (r0[j] * b0 + r0[j + 1] * b1) + (r0[j + 2] * b2 + r0[j + 3] * b3);
            s1 += (r1[j] * b0 + r1[j + 1] * b1) + (r1[j + 2] * b2 + r1[j + 3] * b3);
            s2 += (r2[j] * b0 + r2[j + 1] * b1) + (r2[j + 2] * b2 + r2[j + 3] * b3);
            s3 += (r3[j] * b0 + r3[j + 1] * b1) + (r3[j + 2] * b2 + r3[j + 3] * b3);
            j += 4;
        }
        while j < p {
            let bj = beta[j];
            s0 += r0[j] * bj;
            s1 += r1[j] * bj;
            s2 += r2[j] * bj;
            s3 += r3[j] * bj;
            j += 1;
        }
        out[i] = s0;
        out[i + 1] = s1;
        out[i + 2] = s2;
        out[i + 3] = s3;
        i += 4;
    }
    while i < n {
        out[i] = dot_unrolled4(&x_data[i * p..(i + 1) * p], beta);
        i += 1;
    }
}

/// Computes `y = X * beta` with checked dimensions.
pub fn mat_vec(x: &Matrix, beta: &[f64]) -> QregResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if beta.len() != p {
        return Err(QregError::DimensionMismatch {
            context: "linalg::mat_vec",
            expected: p,
            got: beta.len(),
        });
    }
    let mut out = vec![0.0_f64; n];
    mat_vec_into(x.as_slice(), n, p, beta, &mut out);
    Ok(out)
}

/// Zero-allocation L1-blocked computation of `X^T d` (blockwise Kahan) and `X * beta`.
/// Runs two separate low-register-pressure 4-row loops per 512-row block so `X` stays
/// L1D-resident without spilling vector accumulators.
#[allow(clippy::too_many_arguments)]
pub(crate) fn xt_y_and_mat_vec_into(
    data: &[f64],
    n: usize,
    p: usize,
    d: &[f64],
    beta: &[f64],
    xt_d_sums: &mut [f64],
    xt_d_comps: &mut [f64],
    xt_d_blk: &mut [f64],
    x_beta_out: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    xt_d_sums[..p].fill(0.0);
    xt_d_comps[..p].fill(0.0);

    let p4 = (p / 4) * 4;
    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);

        // Pass A over L1-resident block: out = X * beta (4-row x 4-col accumulators)
        let mut i = row_start;
        while i + 4 <= row_end {
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let mut j = 0_usize;
            while j < p4 {
                let (b0, b1, b2, b3) = (beta[j], beta[j + 1], beta[j + 2], beta[j + 3]);
                s0 += (r0[j] * b0 + r0[j + 1] * b1) + (r0[j + 2] * b2 + r0[j + 3] * b3);
                s1 += (r1[j] * b0 + r1[j + 1] * b1) + (r1[j + 2] * b2 + r1[j + 3] * b3);
                s2 += (r2[j] * b0 + r2[j + 1] * b1) + (r2[j + 2] * b2 + r2[j + 3] * b3);
                s3 += (r3[j] * b0 + r3[j + 1] * b1) + (r3[j + 2] * b2 + r3[j + 3] * b3);
                j += 4;
            }
            while j < p {
                let bj = beta[j];
                s0 += r0[j] * bj;
                s1 += r1[j] * bj;
                s2 += r2[j] * bj;
                s3 += r3[j] * bj;
                j += 1;
            }
            x_beta_out[i] = s0;
            x_beta_out[i + 1] = s1;
            x_beta_out[i + 2] = s2;
            x_beta_out[i + 3] = s3;
            i += 4;
        }
        while i < row_end {
            x_beta_out[i] = dot_unrolled4(&data[i * p..(i + 1) * p], beta);
            i += 1;
        }

        // Pass B over same L1-resident block: X^T d (blockwise Kahan)
        xt_d_blk[..p].fill(0.0);
        i = row_start;
        while i + 4 <= row_end {
            let y0 = d[i];
            let y1 = d[i + 1];
            let y2 = d[i + 2];
            let y3 = d[i + 3];
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                xt_d_blk[j] += (r0[j] * y0 + r1[j] * y1) + (r2[j] * y2 + r3[j] * y3);
            }
            i += 4;
        }
        while i < row_end {
            let yi = d[i];
            if yi != 0.0 {
                let row = &data[i * p..(i + 1) * p];
                for j in 0..p {
                    xt_d_blk[j] += row[j] * yi;
                }
            }
            i += 1;
        }

        for j in 0..p {
            let y = xt_d_blk[j] - xt_d_comps[j];
            let t = xt_d_sums[j] + y;
            xt_d_comps[j] = (t - xt_d_sums[j]) - y;
            xt_d_sums[j] = t;
        }
        row_start = row_end;
    }
}

/// Packed barrier auxiliary scalars per observation (32 bytes = 1 prefetch stream vs 4).
#[derive(Clone, Copy, Default)]
pub(crate) struct BarrierAux {
    pub(crate) qd: f64,
    pub(crate) qs: f64,
    pub(crate) inv_den: f64,
    pub(crate) qv: f64,
}

/// Zero-allocation blocked 4-row unrolled `X^T aux.qv` directly from packed [`BarrierAux`].
pub(crate) fn xt_y_qv_into(
    data: &[f64],
    n: usize,
    p: usize,
    b_aux: &[BarrierAux],
    sums: &mut [f64],
    comps: &mut [f64],
    blk: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    sums[..p].fill(0.0);
    comps[..p].fill(0.0);

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk[..p].fill(0.0);

        let mut i = row_start;
        while i + 4 <= row_end {
            let y0 = b_aux[i].qv;
            let y1 = b_aux[i + 1].qv;
            let y2 = b_aux[i + 2].qv;
            let y3 = b_aux[i + 3].qv;
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                blk[j] += (r0[j] * y0 + r1[j] * y1) + (r2[j] * y2 + r3[j] * y3);
            }
            i += 4;
        }
        while i < row_end {
            let yi = b_aux[i].qv;
            if yi != 0.0 {
                let row = &data[i * p..(i + 1) * p];
                for j in 0..p {
                    blk[j] += row[j] * yi;
                }
            }
            i += 1;
        }

        for j in 0..p {
            let y = blk[j] - comps[j];
            let t = sums[j] + y;
            comps[j] = (t - sums[j]) - y;
            sums[j] = t;
        }
        row_start = row_end;
    }
}

/// Zero-allocation L1-blocked computation of `M = X^T diag(weights) X` AND `X^T aux.qv`
/// with row blocking (`BLOCK_ROWS = 512`), column tiling (`BLOCK_COLS = 32` when `p > 32`),
/// two separate low-register-pressure 4-row loops per block, and blockwise Kahan compensation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn xt_w_x_and_xt_qv_into(
    data: &[f64],
    n: usize,
    p: usize,
    weights: &[f64],
    b_aux: &[BarrierAux],
    out: &mut [f64],
    sums: &mut [f64],
    comps: &mut [f64],
    blk: &mut [f64],
    rhs_sums: &mut [f64],
    rhs_comps: &mut [f64],
    rhs_blk: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    const BLOCK_COLS: usize = 32;
    let tri_len = p * (p + 1) / 2;
    sums[..tri_len].fill(0.0);
    comps[..tri_len].fill(0.0);
    rhs_sums[..p].fill(0.0);
    rhs_comps[..p].fill(0.0);

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);

        // Pass A over L1-resident block: Gram matrix M = X^T diag(w) X (with zero-weight skip)
        blk[..p * p].fill(0.0);
        if p <= BLOCK_COLS {
            let mut i = row_start;
            while i + 4 <= row_end {
                let w0 = weights[i];
                let w1 = weights[i + 1];
                let w2 = weights[i + 2];
                let w3 = weights[i + 3];
                if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                    i += 4;
                    continue;
                }
                let base = i * p;
                let r0 = &data[base..base + p];
                let r1 = &data[base + p..base + 2 * p];
                let r2 = &data[base + 2 * p..base + 3 * p];
                let r3 = &data[base + 3 * p..base + 4 * p];
                for j in 0..p {
                    let wx0 = w0 * r0[j];
                    let wx1 = w1 * r1[j];
                    let wx2 = w2 * r2[j];
                    let wx3 = w3 * r3[j];
                    let dst = &mut blk[j * p + j..j * p + p];
                    let s0 = &r0[j..p];
                    let s1 = &r1[j..p];
                    let s2 = &r2[j..p];
                    let s3 = &r3[j..p];
                    for k in 0..(p - j) {
                        dst[k] += (wx0 * s0[k] + wx1 * s1[k]) + (wx2 * s2[k] + wx3 * s3[k]);
                    }
                }
                i += 4;
            }
            while i < row_end {
                let wi = weights[i];
                if wi != 0.0 {
                    let row = &data[i * p..(i + 1) * p];
                    for j in 0..p {
                        let wxj = wi * row[j];
                        let dst = &mut blk[j * p + j..j * p + p];
                        let src = &row[j..p];
                        for k in 0..(p - j) {
                            dst[k] += wxj * src[k];
                        }
                    }
                }
                i += 1;
            }
        } else {
            let mut jj = 0_usize;
            while jj < p {
                let j_end = (jj + BLOCK_COLS).min(p);
                let mut kk = jj;
                while kk < p {
                    let k_end = (kk + BLOCK_COLS).min(p);
                    let mut i = row_start;
                    while i + 4 <= row_end {
                        let w0 = weights[i];
                        let w1 = weights[i + 1];
                        let w2 = weights[i + 2];
                        let w3 = weights[i + 3];
                        if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                            i += 4;
                            continue;
                        }
                        let base = i * p;
                        let r0 = &data[base..base + p];
                        let r1 = &data[base + p..base + 2 * p];
                        let r2 = &data[base + 2 * p..base + 3 * p];
                        let r3 = &data[base + 3 * p..base + 4 * p];
                        for j in jj..j_end {
                            let k0 = if kk == jj { j } else { kk };
                            let wx0 = w0 * r0[j];
                            let wx1 = w1 * r1[j];
                            let wx2 = w2 * r2[j];
                            let wx3 = w3 * r3[j];
                            let dst = &mut blk[j * p + k0..j * p + k_end];
                            let s0 = &r0[k0..k_end];
                            let s1 = &r1[k0..k_end];
                            let s2 = &r2[k0..k_end];
                            let s3 = &r3[k0..k_end];
                            for k in 0..(k_end - k0) {
                                dst[k] += (wx0 * s0[k] + wx1 * s1[k]) + (wx2 * s2[k] + wx3 * s3[k]);
                            }
                        }
                        i += 4;
                    }
                    while i < row_end {
                        let wi = weights[i];
                        if wi != 0.0 {
                            let row = &data[i * p..(i + 1) * p];
                            for j in jj..j_end {
                                let k0 = if kk == jj { j } else { kk };
                                let wxj = wi * row[j];
                                let dst = &mut blk[j * p + k0..j * p + k_end];
                                let src = &row[k0..k_end];
                                for k in 0..(k_end - k0) {
                                    dst[k] += wxj * src[k];
                                }
                            }
                        }
                        i += 1;
                    }
                    kk = k_end;
                }
                jj = j_end;
            }
        }

        // Pass B over same L1-resident block: X^T aux.qv
        rhs_blk[..p].fill(0.0);
        let mut i = row_start;
        while i + 4 <= row_end {
            let y0 = b_aux[i].qv;
            let y1 = b_aux[i + 1].qv;
            let y2 = b_aux[i + 2].qv;
            let y3 = b_aux[i + 3].qv;
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                rhs_blk[j] += (r0[j] * y0 + r1[j] * y1) + (r2[j] * y2 + r3[j] * y3);
            }
            i += 4;
        }
        while i < row_end {
            let yi = b_aux[i].qv;
            if yi != 0.0 {
                let row = &data[i * p..(i + 1) * p];
                for j in 0..p {
                    rhs_blk[j] += row[j] * yi;
                }
            }
            i += 1;
        }

        let mut idx = 0_usize;
        for j in 0..p {
            let row_blk = &blk[j * p + j..j * p + p];
            for &term in row_blk {
                let y = term - comps[idx];
                let t = sums[idx] + y;
                comps[idx] = (t - sums[idx]) - y;
                sums[idx] = t;
                idx += 1;
            }
            let ry = rhs_blk[j] - rhs_comps[j];
            let rt = rhs_sums[j] + ry;
            rhs_comps[j] = (rt - rhs_sums[j]) - ry;
            rhs_sums[j] = rt;
        }
        row_start = row_end;
    }

    let mut idx = 0_usize;
    for j in 0..p {
        for k in j..p {
            let val = sums[idx];
            out[j * p + k] = val;
            out[k * p + j] = val;
            idx += 1;
        }
    }
}

/// Computes `X_B^T X_B` directly over a sparse active row index list (avoiding a full scan over `n`).
pub(crate) fn xt_w_x_sparse_rows(data: &[f64], p: usize, active_indices: &[usize]) -> Matrix {
    let mut out = vec![0.0_f64; p * p];
    for &i in active_indices {
        let row = &data[i * p..(i + 1) * p];
        for j in 0..p {
            let xj = row[j];
            let dst = &mut out[j * p + j..j * p + p];
            let src = &row[j..p];
            for k in 0..(p - j) {
                dst[k] += xj * src[k];
            }
        }
    }
    for j in 0..p {
        for k in (j + 1)..p {
            out[k * p + j] = out[j * p + k];
        }
    }
    Matrix::from_raw_trusted(p, p, out)
}

/// Zero-allocation blocked 4-row unrolled `M = X^T diag(weights) X` with column tiling
/// for large `p` and blockwise Kahan merge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn xt_w_x_into(
    data: &[f64],
    n: usize,
    p: usize,
    weights: &[f64],
    out: &mut [f64],
    sums: &mut [f64],
    comps: &mut [f64],
    blk: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    const BLOCK_COLS: usize = 32;
    let tri_len = p * (p + 1) / 2;
    sums[..tri_len].fill(0.0);
    comps[..tri_len].fill(0.0);

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk[..p * p].fill(0.0);

        if p <= BLOCK_COLS {
            let mut i = row_start;
            while i + 4 <= row_end {
                let w0 = weights[i];
                let w1 = weights[i + 1];
                let w2 = weights[i + 2];
                let w3 = weights[i + 3];
                if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                    i += 4;
                    continue;
                }
                let base = i * p;
                let r0 = &data[base..base + p];
                let r1 = &data[base + p..base + 2 * p];
                let r2 = &data[base + 2 * p..base + 3 * p];
                let r3 = &data[base + 3 * p..base + 4 * p];

                for j in 0..p {
                    let wx0 = w0 * r0[j];
                    let wx1 = w1 * r1[j];
                    let wx2 = w2 * r2[j];
                    let wx3 = w3 * r3[j];
                    let dst = &mut blk[j * p + j..j * p + p];
                    let s0 = &r0[j..p];
                    let s1 = &r1[j..p];
                    let s2 = &r2[j..p];
                    let s3 = &r3[j..p];
                    for k in 0..(p - j) {
                        dst[k] += (wx0 * s0[k] + wx1 * s1[k]) + (wx2 * s2[k] + wx3 * s3[k]);
                    }
                }
                i += 4;
            }
            while i < row_end {
                let wi = weights[i];
                if wi != 0.0 {
                    let row = &data[i * p..(i + 1) * p];
                    for j in 0..p {
                        let wxj = wi * row[j];
                        let dst = &mut blk[j * p + j..j * p + p];
                        let src = &row[j..p];
                        for k in 0..(p - j) {
                            dst[k] += wxj * src[k];
                        }
                    }
                }
                i += 1;
            }
        } else {
            let mut jj = 0_usize;
            while jj < p {
                let j_end = (jj + BLOCK_COLS).min(p);
                let mut kk = jj;
                while kk < p {
                    let k_end = (kk + BLOCK_COLS).min(p);
                    let mut i = row_start;
                    while i + 4 <= row_end {
                        let w0 = weights[i];
                        let w1 = weights[i + 1];
                        let w2 = weights[i + 2];
                        let w3 = weights[i + 3];
                        if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                            i += 4;
                            continue;
                        }
                        let base = i * p;
                        let r0 = &data[base..base + p];
                        let r1 = &data[base + p..base + 2 * p];
                        let r2 = &data[base + 2 * p..base + 3 * p];
                        let r3 = &data[base + 3 * p..base + 4 * p];
                        for j in jj..j_end {
                            let k0 = if kk == jj { j } else { kk };
                            let wx0 = w0 * r0[j];
                            let wx1 = w1 * r1[j];
                            let wx2 = w2 * r2[j];
                            let wx3 = w3 * r3[j];
                            let dst = &mut blk[j * p + k0..j * p + k_end];
                            let s0 = &r0[k0..k_end];
                            let s1 = &r1[k0..k_end];
                            let s2 = &r2[k0..k_end];
                            let s3 = &r3[k0..k_end];
                            for k in 0..(k_end - k0) {
                                dst[k] += (wx0 * s0[k] + wx1 * s1[k]) + (wx2 * s2[k] + wx3 * s3[k]);
                            }
                        }
                        i += 4;
                    }
                    while i < row_end {
                        let wi = weights[i];
                        if wi != 0.0 {
                            let row = &data[i * p..(i + 1) * p];
                            for j in jj..j_end {
                                let k0 = if kk == jj { j } else { kk };
                                let wxj = wi * row[j];
                                let dst = &mut blk[j * p + k0..j * p + k_end];
                                let src = &row[k0..k_end];
                                for k in 0..(k_end - k0) {
                                    dst[k] += wxj * src[k];
                                }
                            }
                        }
                        i += 1;
                    }
                    kk = k_end;
                }
                jj = j_end;
            }
        }

        let mut idx = 0_usize;
        for j in 0..p {
            let row_blk = &blk[j * p + j..j * p + p];
            for &term in row_blk {
                let y = term - comps[idx];
                let t = sums[idx] + y;
                comps[idx] = (t - sums[idx]) - y;
                sums[idx] = t;
                idx += 1;
            }
        }
        row_start = row_end;
    }

    let mut idx = 0_usize;
    for j in 0..p {
        for k in j..p {
            let val = sums[idx];
            out[j * p + k] = val;
            out[k * p + j] = val;
            idx += 1;
        }
    }
}

/// Computes the symmetric weighted Gram matrix `M = X^T diag(weights) X` (`p x p`)
/// using blocked 4x-unrolled SIMD accumulation with Kahan block compensation.
pub fn xt_w_x(x: &Matrix, weights: &[f64]) -> QregResult<Matrix> {
    let n = x.nrows();
    let p = x.ncols();
    if weights.len() != n {
        return Err(QregError::DimensionMismatch {
            context: "linalg::xt_w_x",
            expected: n,
            got: weights.len(),
        });
    }
    let tri_len = p * (p + 1) / 2;
    let mut sums = vec![0.0_f64; tri_len];
    let mut comps = vec![0.0_f64; tri_len];
    let mut blk = vec![0.0_f64; p * p];
    let mut out = vec![0.0_f64; p * p];
    xt_w_x_into(
        x.as_slice(),
        n,
        p,
        weights,
        &mut out,
        &mut sums,
        &mut comps,
        &mut blk,
    );
    Matrix::new(p, p, out)
}

/// Zero-allocation blocked 4-row unrolled `X^T rhs` with blockwise Kahan compensation.
pub(crate) fn xt_y_into(
    data: &[f64],
    n: usize,
    p: usize,
    rhs: &[f64],
    sums: &mut [f64],
    comps: &mut [f64],
    blk: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    sums[..p].fill(0.0);
    comps[..p].fill(0.0);

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk[..p].fill(0.0);

        let mut i = row_start;
        while i + 4 <= row_end {
            let y0 = rhs[i];
            let y1 = rhs[i + 1];
            let y2 = rhs[i + 2];
            let y3 = rhs[i + 3];
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                blk[j] += (r0[j] * y0 + r1[j] * y1) + (r2[j] * y2 + r3[j] * y3);
            }
            i += 4;
        }
        while i < row_end {
            let yi = rhs[i];
            if yi != 0.0 {
                let row = &data[i * p..(i + 1) * p];
                for j in 0..p {
                    blk[j] += row[j] * yi;
                }
            }
            i += 1;
        }

        for j in 0..p {
            let y = blk[j] - comps[j];
            let t = sums[j] + y;
            comps[j] = (t - sums[j]) - y;
            sums[j] = t;
        }
        row_start = row_end;
    }
}

/// Computes `X^T 1_n` (`p` column sums) and `X^T rhs` in a single cache-blocked pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn xt_col_sums_and_xt_y_into(
    data: &[f64],
    n: usize,
    p: usize,
    rhs: &[f64],
    c_sums: &mut [f64],
    c_comps: &mut [f64],
    c_blk: &mut [f64],
    y_sums: &mut [f64],
    y_comps: &mut [f64],
    y_blk: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    c_sums[..p].fill(0.0);
    c_comps[..p].fill(0.0);
    y_sums[..p].fill(0.0);
    y_comps[..p].fill(0.0);

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        c_blk[..p].fill(0.0);
        y_blk[..p].fill(0.0);
        let mut i = row_start;
        while i + 4 <= row_end {
            let y0 = rhs[i];
            let y1 = rhs[i + 1];
            let y2 = rhs[i + 2];
            let y3 = rhs[i + 3];
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                c_blk[j] += (r0[j] + r1[j]) + (r2[j] + r3[j]);
                y_blk[j] += (r0[j] * y0 + r1[j] * y1) + (r2[j] * y2 + r3[j] * y3);
            }
            i += 4;
        }
        while i < row_end {
            let yi = rhs[i];
            let row = &data[i * p..(i + 1) * p];
            for j in 0..p {
                let xj = row[j];
                c_blk[j] += xj;
                y_blk[j] += xj * yi;
            }
            i += 1;
        }
        for j in 0..p {
            let cy = c_blk[j] - c_comps[j];
            let ct = c_sums[j] + cy;
            c_comps[j] = (ct - c_sums[j]) - cy;
            c_sums[j] = ct;

            let yy = y_blk[j] - y_comps[j];
            let yt = y_sums[j] + yy;
            y_comps[j] = (yt - y_sums[j]) - yy;
            y_sums[j] = yt;
        }
        row_start = row_end;
    }
}

/// Computes `X^T 1_n` (`p` column sums) without allocating an `n`-element ones vector.
pub(crate) fn xt_col_sums(x: &Matrix) -> Vec<f64> {
    const BLOCK_ROWS: usize = 512;
    let n = x.nrows();
    let p = x.ncols();
    let data = x.as_slice();
    let mut sums = vec![0.0_f64; p];
    let mut comps = vec![0.0_f64; p];
    let mut blk = vec![0.0_f64; p];

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk.fill(0.0);
        let mut i = row_start;
        while i + 4 <= row_end {
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                blk[j] += (r0[j] + r1[j]) + (r2[j] + r3[j]);
            }
            i += 4;
        }
        while i < row_end {
            let row = &data[i * p..(i + 1) * p];
            for j in 0..p {
                blk[j] += row[j];
            }
            i += 1;
        }
        for j in 0..p {
            let y = blk[j] - comps[j];
            let t = sums[j] + y;
            comps[j] = (t - sums[j]) - y;
            sums[j] = t;
        }
        row_start = row_end;
    }
    sums
}

/// Zero-allocation blocked 4-row unrolled `X^T (weights .* rhs)` with blockwise Kahan compensation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn xt_w_y_into(
    data: &[f64],
    n: usize,
    p: usize,
    weights: &[f64],
    rhs: &[f64],
    sums: &mut [f64],
    comps: &mut [f64],
    blk: &mut [f64],
) {
    const BLOCK_ROWS: usize = 512;
    sums[..p].fill(0.0);
    comps[..p].fill(0.0);

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk[..p].fill(0.0);

        let mut i = row_start;
        while i + 4 <= row_end {
            let wr0 = weights[i] * rhs[i];
            let wr1 = weights[i + 1] * rhs[i + 1];
            let wr2 = weights[i + 2] * rhs[i + 2];
            let wr3 = weights[i + 3] * rhs[i + 3];
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                blk[j] += (r0[j] * wr0 + r1[j] * wr1) + (r2[j] * wr2 + r3[j] * wr3);
            }
            i += 4;
        }
        while i < row_end {
            let wr = weights[i] * rhs[i];
            if wr != 0.0 {
                let row = &data[i * p..(i + 1) * p];
                for j in 0..p {
                    blk[j] += row[j] * wr;
                }
            }
            i += 1;
        }

        for j in 0..p {
            let y = blk[j] - comps[j];
            let t = sums[j] + y;
            comps[j] = (t - sums[j]) - y;
            sums[j] = t;
        }
        row_start = row_end;
    }
}

/// Computes `X^T (weights .* rhs)` (`p`-vector) using blocked 4x-unrolled SIMD accumulation
/// with Kahan block compensation.
pub fn xt_w_y(x: &Matrix, weights: &[f64], rhs: &[f64]) -> QregResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if weights.len() != n {
        return Err(QregError::DimensionMismatch {
            context: "linalg::xt_w_y (weights)",
            expected: n,
            got: weights.len(),
        });
    }
    if rhs.len() != n {
        return Err(QregError::DimensionMismatch {
            context: "linalg::xt_w_y (rhs)",
            expected: n,
            got: rhs.len(),
        });
    }
    let mut sums = vec![0.0_f64; p];
    let mut comps = vec![0.0_f64; p];
    let mut blk = vec![0.0_f64; p];
    xt_w_y_into(
        x.as_slice(),
        n,
        p,
        weights,
        rhs,
        &mut sums,
        &mut comps,
        &mut blk,
    );
    Ok(sums)
}

/// Equilibrates the columns of `x` by their RMS norm `sqrt(sum_i x_{ij}^2 / n)`.
pub fn equilibrate_columns(x: &Matrix) -> QregResult<EquilibratedMatrix> {
    const BLOCK_ROWS: usize = 512;
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(QregError::InsufficientObservations { n, p });
    }
    let data = x.as_slice();
    let mut sum_sq = vec![0.0_f64; p];
    let mut comp = vec![0.0_f64; p];
    let mut blk = vec![0.0_f64; p];

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk.fill(0.0);
        let mut i = row_start;
        while i + 4 <= row_end {
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                blk[j] += (r0[j] * r0[j] + r1[j] * r1[j]) + (r2[j] * r2[j] + r3[j] * r3[j]);
            }
            i += 4;
        }
        while i < row_end {
            let row = &data[i * p..(i + 1) * p];
            for j in 0..p {
                blk[j] += row[j] * row[j];
            }
            i += 1;
        }
        for j in 0..p {
            let y = blk[j] - comp[j];
            let t = sum_sq[j] + y;
            comp[j] = (t - sum_sq[j]) - y;
            sum_sq[j] = t;
        }
        row_start = row_end;
    }

    let nf = n as f64;
    let mut scales = vec![1.0_f64; p];
    let mut inv_scales = vec![1.0_f64; p];
    for j in 0..p {
        let rms = (sum_sq[j] / nf).sqrt();
        if rms > 1e-12 && rms.is_finite() {
            scales[j] = rms;
            inv_scales[j] = 1.0 / rms;
        }
    }
    let mut scaled = vec![0.0_f64; n * p];
    for i in 0..n {
        let src = &data[i * p..(i + 1) * p];
        let dst = &mut scaled[i * p..(i + 1) * p];
        for j in 0..p {
            let v = src[j] * inv_scales[j];
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "equilibrate_columns",
                    index: i * p + j,
                });
            }
            dst[j] = v;
        }
    }
    Ok(EquilibratedMatrix {
        matrix: Matrix {
            nrows: n,
            ncols: p,
            data: scaled,
        },
        scales,
    })
}

/// Fused observation-weight absorption and column RMS equilibration in a single allocation.
/// When `weights` is `None`, delegates directly to [`equilibrate_columns`].
pub(crate) fn equilibrate_columns_weighted(
    x: &Matrix,
    weights: Option<&[f64]>,
) -> QregResult<EquilibratedMatrix> {
    let Some(w) = weights else {
        return equilibrate_columns(x);
    };
    const BLOCK_ROWS: usize = 512;
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(QregError::InsufficientObservations { n, p });
    }
    let data = x.as_slice();
    let mut sum_sq = vec![0.0_f64; p];
    let mut comp = vec![0.0_f64; p];
    let mut blk = vec![0.0_f64; p];

    let mut row_start = 0_usize;
    while row_start < n {
        let row_end = (row_start + BLOCK_ROWS).min(n);
        blk.fill(0.0);
        let mut i = row_start;
        while i + 4 <= row_end {
            let w0 = w[i];
            let w1 = w[i + 1];
            let w2 = w[i + 2];
            let w3 = w[i + 3];
            let ws0 = w0 * w0;
            let ws1 = w1 * w1;
            let ws2 = w2 * w2;
            let ws3 = w3 * w3;
            let base = i * p;
            let r0 = &data[base..base + p];
            let r1 = &data[base + p..base + 2 * p];
            let r2 = &data[base + 2 * p..base + 3 * p];
            let r3 = &data[base + 3 * p..base + 4 * p];
            for j in 0..p {
                blk[j] += (ws0 * r0[j] * r0[j] + ws1 * r1[j] * r1[j])
                    + (ws2 * r2[j] * r2[j] + ws3 * r3[j] * r3[j]);
            }
            i += 4;
        }
        while i < row_end {
            let ws = w[i] * w[i];
            let row = &data[i * p..(i + 1) * p];
            for j in 0..p {
                blk[j] += ws * row[j] * row[j];
            }
            i += 1;
        }
        for j in 0..p {
            let y = blk[j] - comp[j];
            let t = sum_sq[j] + y;
            comp[j] = (t - sum_sq[j]) - y;
            sum_sq[j] = t;
        }
        row_start = row_end;
    }

    let nf = n as f64;
    let mut scales = vec![1.0_f64; p];
    let mut inv_scales = vec![1.0_f64; p];
    for j in 0..p {
        let rms = (sum_sq[j] / nf).sqrt();
        if rms > 1e-12 && rms.is_finite() {
            scales[j] = rms;
            inv_scales[j] = 1.0 / rms;
        }
    }
    let mut scaled = vec![0.0_f64; n * p];
    for i in 0..n {
        let wi = w[i];
        let src = &data[i * p..(i + 1) * p];
        let dst = &mut scaled[i * p..(i + 1) * p];
        for j in 0..p {
            let v = (wi * src[j]) * inv_scales[j];
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "equilibrate_columns_weighted",
                    index: i * p + j,
                });
            }
            dst[j] = v;
        }
    }
    Ok(EquilibratedMatrix {
        matrix: Matrix {
            nrows: n,
            ncols: p,
            data: scaled,
        },
        scales,
    })
}

/// Compensated summation of an `f64` slice using 4x-unrolled SIMD blocks of 1024 elements
/// merged with Kahan compensation across blocks.
pub fn kahan_sum(values: &[f64]) -> f64 {
    const BLOCK: usize = 1024;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for block in values.chunks(BLOCK) {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (chunks, rem) = block.as_chunks::<4>();
        for ch in chunks {
            s0 += ch[0];
            s1 += ch[1];
            s2 += ch[2];
            s3 += ch[3];
        }
        let mut bsum = (s0 + s1) + (s2 + s3);
        for &x in rem {
            bsum += x;
        }
        let y = bsum - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Compensated dot product of two equal-length slices using 4x-unrolled SIMD blocks of 1024
/// elements merged with Kahan compensation across blocks.
pub fn dot_kahan(a: &[f64], b: &[f64]) -> QregResult<f64> {
    if a.len() != b.len() {
        return Err(QregError::DimensionMismatch {
            context: "linalg::dot_kahan",
            expected: a.len(),
            got: b.len(),
        });
    }
    const BLOCK: usize = 1024;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (ba, bb) in a.chunks(BLOCK).zip(b.chunks(BLOCK)) {
        let bsum = dot_unrolled4(ba, bb);
        let adjusted = bsum - comp;
        let t = sum + adjusted;
        comp = (t - sum) - adjusted;
        sum = t;
    }
    Ok(sum)
}

/// Numerically overflow-safe Euclidean norm `||v||_2` with fast 4x-unrolled SIMD path in normal range.
pub fn norm2(values: &[f64]) -> f64 {
    let fast_sq = dot_self_unrolled4(values);
    if fast_sq > 1e-200 && fast_sq < 1e200 {
        return fast_sq.sqrt();
    }
    let mut max_abs = 0.0_f64;
    for &v in values {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv_max = 1.0 / max_abs;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for block in values.chunks(1024) {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (chunks, rem) = block.as_chunks::<4>();
        for ch in chunks {
            let a0 = ch[0] * inv_max;
            let a1 = ch[1] * inv_max;
            let a2 = ch[2] * inv_max;
            let a3 = ch[3] * inv_max;
            s0 += a0 * a0;
            s1 += a1 * a1;
            s2 += a2 * a2;
            s3 += a3 * a3;
        }
        let mut bsum = (s0 + s1) + (s2 + s3);
        for &v in rem {
            let s = v * inv_max;
            bsum += s * s;
        }
        let y = bsum - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    max_abs * sum.sqrt()
}

/// Welford single-pass mean and unbiased sample variance (`ddof = 1`).
pub fn welford_mean_var(values: &[f64]) -> QregResult<(f64, f64)> {
    if values.len() < 2 {
        return Err(QregError::InsufficientObservations {
            n: values.len(),
            p: 1,
        });
    }
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (idx, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "linalg::welford_mean_var",
                index: idx,
            });
        }
        let n = (idx + 1) as f64;
        let delta = x - mean;
        mean += delta / n;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    Ok((mean, m2 / ((values.len() - 1) as f64)))
}

/// Numerically stable `log(sum_i exp(v_i))` using max-shift log-sum-exp.
pub fn log_sum_exp(values: &[f64]) -> QregResult<f64> {
    if values.is_empty() {
        return Err(QregError::InsufficientObservations { n: 0, p: 1 });
    }
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "linalg::log_sum_exp",
                index: idx,
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0_f64;
    for &v in values {
        sum += (v - max_val).exp();
    }
    Ok(max_val + sum.ln())
}

/// High-precision complementary error function `erfc(x)` using Cody's (1969) rational
/// Chebyshev approximations, accurate to `< 1e-15` across all `f64` values.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    let ax = x.abs();
    if ax < 0.46875 {
        1.0 - erf_small(x)
    } else if ax <= 4.0 {
        let res = erfc_medium(ax);
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else if ax < 26.543 {
        let res = erfc_large(ax);
        if x < 0.0 {
            2.0 - res
        } else {
            res
        }
    } else if x < 0.0 {
        2.0
    } else {
        0.0
    }
}

/// High-precision error function `erf(x)` accurate to `< 1e-15`.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax < 0.46875 {
        erf_small(x)
    } else {
        let res = 1.0 - erfc(ax);
        if x < 0.0 {
            -res
        } else {
            res
        }
    }
}

#[allow(clippy::excessive_precision)]
fn erf_small(x: f64) -> f64 {
    const A: [f64; 5] = [
        3.161_123_743_870_565_6e0,
        1.138_641_541_510_501_6e2,
        3.774_852_376_853_020_2e2,
        3.209_377_589_138_469_5e3,
        1.857_777_061_846_031_5e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412_1e1,
        2.440_246_379_344_441_7e2,
        1.282_616_526_077_372_3e3,
        2.844_236_833_439_170_6e3,
    ];
    let ysq = x * x;
    let mut xnum = A[4] * ysq;
    let mut xden = ysq;
    for i in 0..3 {
        xnum = (xnum + A[i]) * ysq;
        xden = (xden + B[i]) * ysq;
    }
    x * (xnum + A[3]) / (xden + B[3])
}

#[allow(clippy::excessive_precision)]
fn erfc_medium(ax: f64) -> f64 {
    const C: [f64; 9] = [
        5.641_884_969_886_700_9e-1,
        8.883_149_794_388_375_9e0,
        6.611_919_063_714_163_0e1,
        2.986_351_381_974_001_3e2,
        8.819_522_212_417_690_9e2,
        1.712_047_612_634_070_6e3,
        2.051_078_377_826_071_5e3,
        1.230_339_354_797_997_3e3,
        2.153_115_354_744_038_5e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_5e1,
        1.176_939_508_913_125_0e2,
        5.371_811_018_620_098_6e2,
        1.621_389_574_566_690_2e3,
        3.290_799_235_733_459_6e3,
        4.362_619_090_143_247_2e3,
        3.439_367_674_143_721_6e3,
        1.230_339_354_803_749_4e3,
    ];
    let mut xnum = C[8] * ax;
    let mut xden = ax;
    for i in 0..7 {
        xnum = (xnum + C[i]) * ax;
        xden = (xden + D[i]) * ax;
    }
    let res = (xnum + C[7]) / (xden + D[7]);
    let ysq = (ax * 16.0).trunc() / 16.0;
    let del = (ax - ysq) * (ax + ysq);
    (-ysq * ysq).exp() * (-del).exp() * res
}

#[allow(clippy::excessive_precision)]
fn erfc_large(ax: f64) -> f64 {
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_227_7e-2,
        6.587_491_615_298_378_0e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_4e0,
        1.872_952_849_923_460_5e0,
        5.279_051_029_514_284_1e-1,
        6.051_834_131_244_131_9e-2,
        2.335_204_976_268_691_9e-3,
    ];
    const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;
    let ysq = 1.0 / (ax * ax);
    let mut xnum = P[5] * ysq;
    let mut xden = ysq;
    for i in 0..4 {
        xnum = (xnum + P[i]) * ysq;
        xden = (xden + Q[i]) * ysq;
    }
    let res = ysq * (xnum + P[4]) / (xden + Q[4]);
    let res = (INV_SQRT_PI - res) / ax;
    let ysq_t = (ax * 16.0).trunc() / 16.0;
    let del = (ax - ysq_t) * (ax + ysq_t);
    (-ysq_t * ysq_t).exp() * (-del).exp() * res
}

/// Standard normal probability density function `phi(z)`.
#[inline]
pub fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function `Phi(z)`, accurate to `< 1e-15`.
#[inline]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * FRAC_1_SQRT_2)
}

/// Standard normal inverse CDF (probit) `Phi^{-1}(p)` for `p in (0, 1)`, accurate to `< 1e-15`.
#[allow(clippy::excessive_precision)]
pub fn normal_inv_cdf(p: f64) -> QregResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: p });
    }
    // Acklam rational approximation (< 1.15e-9 error), refined by two Halley steps
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps to full IEEE-754 precision (< 1e-15)
    for _ in 0..2 {
        let err = if p <= 0.5 {
            normal_cdf(x) - p
        } else {
            (1.0 - p) - normal_cdf(-x)
        };
        let pdf = normal_pdf(x);
        if pdf == 0.0 {
            break;
        }
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Natural logarithm of the Gamma function `ln Gamma(x)` for `x > 0` via Lanczos approximation,
/// accurate to `< 1e-14`.
pub fn ln_gamma(x: f64) -> QregResult<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "x",
            reason: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const G: f64 = 7.0;
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        return Ok(PI.ln() - sin_pi_x.abs().ln() - ln_gamma(1.0 - x)?);
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + G + 0.5;
    Ok(HALF_LN_2PI + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Natural logarithm of the Beta function `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)`.
pub fn ln_beta(a: f64, b: f64) -> QregResult<f64> {
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`,
/// accurate to `< 1e-13`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> QregResult<f64> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(QregError::InvalidParameter {
            name: "x",
            reason: format!("incomplete beta requires x in [0, 1], got {x}"),
        });
    }
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "a,b",
            reason: format!("incomplete beta requires a > 0 and b > 0, got a={a}, b={b}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let lnb = ln_beta(a, b)?;
    let bt = (a * x.ln() + b * (-x).ln_1p() - lnb).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(x, a, b) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(1.0 - x, b, a) / b).clamp(0.0, 1.0))
    }
}

fn betacf(x: f64, a: f64, b: f64) -> f64 {
    const MAX_ITER: usize = 1_000;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized lower incomplete gamma function `P(a, x)` for `a > 0, x >= 0`, accurate to `< 1e-13`.
pub fn regularized_incomplete_gamma_p(a: f64, x: f64) -> QregResult<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(QregError::InvalidParameter {
            name: "a,x",
            reason: format!("incomplete gamma requires a > 0 and x >= 0, got a={a}, x={x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        Ok(gamma_series(a, x)?.clamp(0.0, 1.0))
    } else {
        Ok((1.0 - gamma_cf(a, x)?).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`.
pub fn regularized_incomplete_gamma_q(a: f64, x: f64) -> QregResult<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(QregError::InvalidParameter {
            name: "a,x",
            reason: format!("incomplete gamma requires a > 0 and x >= 0, got a={a}, x={x}"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok((1.0 - gamma_series(a, x)?).clamp(0.0, 1.0))
    } else {
        Ok(gamma_cf(a, x)?.clamp(0.0, 1.0))
    }
}

fn gamma_series(a: f64, x: f64) -> QregResult<f64> {
    let gln = ln_gamma(a)?;
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    let max_iter = 1_000_usize.max(((25.0 * a.sqrt()) as usize).min(20_000));
    for _ in 0..max_iter {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            break;
        }
    }
    Ok(sum * (-x + a * x.ln() - gln).exp())
}

fn gamma_cf(a: f64, x: f64) -> QregResult<f64> {
    const FPMIN: f64 = 1e-300;
    let gln = ln_gamma(a)?;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    let max_iter = 1_000_usize.max(((25.0 * a.sqrt()) as usize).min(20_000));
    for i in 1..=max_iter {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    Ok((-x + a * x.ln() - gln).exp() * h)
}

/// Chi-squared CDF `P(Chi2_df <= x)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> QregResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("chi2_cdf requires df > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "chi2_cdf",
            index: 0,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_incomplete_gamma_p(0.5 * df, 0.5 * x)
}

/// Snedecor `F` distribution CDF `P(F_{df1, df2} <= x)` for `df1 > 0, df2 > 0`.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> QregResult<f64> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df1,df2",
            reason: format!("f_cdf requires df1 > 0 and df2 > 0, got ({df1}, {df2})"),
        });
    }
    if !x.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "f_cdf",
            index: 0,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let ratio = (df1 / df2) * x;
    if !ratio.is_finite() {
        return Ok(1.0);
    }
    let z = ratio / (1.0 + ratio);
    regularized_incomplete_beta(z, 0.5 * df1, 0.5 * df2)
}

/// Student's `t` probability density function `f_{df}(t)`.
pub fn student_t_pdf(t: f64, df: f64) -> QregResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("student_t_pdf requires df > 0, got {df}"),
        });
    }
    if df > 1e9 {
        return Ok(normal_pdf(t));
    }
    let log_norm = ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * PI).ln();
    let ratio = (t / df.sqrt()) * (t / df.sqrt());
    if !ratio.is_finite() {
        return Ok(0.0);
    }
    Ok((log_norm - 0.5 * (df + 1.0) * ratio.ln_1p()).exp())
}

/// Student's `t` cumulative distribution function `P(T_df <= t)`.
pub fn student_t_cdf(t: f64, df: f64) -> QregResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("student_t_cdf requires df > 0, got {df}"),
        });
    }
    if !t.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "student_t_cdf",
            index: 0,
        });
    }
    if t == 0.0 {
        return Ok(0.5);
    }
    if df > 1e9 {
        return Ok(normal_cdf(t));
    }
    let t2 = t * t;
    if t2 <= df {
        let z = t2 / (df + t2);
        let center = 0.5 * regularized_incomplete_beta(z, 0.5, 0.5 * df)?;
        if t > 0.0 {
            Ok(0.5 + center)
        } else {
            Ok(0.5 - center)
        }
    } else {
        let p_two_sided = student_t_two_sided_pvalue(t, df)?;
        if t > 0.0 {
            Ok(1.0 - 0.5 * p_two_sided)
        } else {
            Ok(0.5 * p_two_sided)
        }
    }
}

/// Two-sided survival probability `P(|T_df| >= |t|)` for Student's `t` distribution.
pub fn student_t_two_sided_pvalue(t_stat: f64, df: f64) -> QregResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("student_t_two_sided_pvalue requires df > 0, got {df}"),
        });
    }
    if !t_stat.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "student_t_two_sided_pvalue",
            index: 0,
        });
    }
    if t_stat == 0.0 {
        return Ok(1.0);
    }
    if df > 1e9 {
        return Ok(erfc(t_stat.abs() * FRAC_1_SQRT_2));
    }
    let t2 = t_stat * t_stat;
    if t2 <= df {
        let z = t2 / (df + t2);
        Ok((1.0 - regularized_incomplete_beta(z, 0.5, 0.5 * df)?).clamp(0.0, 1.0))
    } else {
        let x = df / (df + t2);
        regularized_incomplete_beta(x, 0.5 * df, 0.5)
    }
}

/// Upper quantile `t_{df, p}` of Student's `t` distribution for `p in (0, 1)`, accurate to `< 1e-12`.
pub fn student_t_inv_cdf(p: f64, df: f64) -> QregResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: p });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("student_t_inv_cdf requires df > 0, got {df}"),
        });
    }
    if (p - 0.5).abs() == 0.0 {
        return Ok(0.0);
    }
    if df > 1e9 {
        return normal_inv_cdf(p);
    }
    // Exact closed forms for df = 1 (Cauchy) and df = 2
    if (df - 1.0).abs() < 1e-14 {
        return Ok((PI * (p - 0.5)).tan());
    }
    if (df - 2.0).abs() < 1e-14 {
        return Ok((2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt());
    }

    // Solve symmetrically for q = max(p, 1 - p) in (0.5, 1)
    let sign = if p >= 0.5 { 1.0 } else { -1.0 };
    let q = if p >= 0.5 { p } else { 1.0 - p };
    let tail = 2.0 * (1.0 - q); // target two-sided p-value in (0, 1)

    // Cornish-Fisher initial approximation
    let z = normal_inv_cdf(q)?;
    let z2 = z * z;
    let g1 = (z2 + 1.0) * z / 4.0;
    let g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
    let g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0;
    let mut t = (z + g1 / df + g2 / (df * df) + g3 / (df * df * df)).max(0.0);

    // Establish tight bracket [lo, hi] where two_sided_pvalue(lo) >= tail >= two_sided_pvalue(hi)
    let mut lo = 0.0_f64;
    let mut hi = t.max(1.0);
    while student_t_two_sided_pvalue(hi, df)? > tail {
        lo = hi;
        hi *= 2.0;
        if hi > 1e150 {
            break;
        }
    }
    if t <= lo || t >= hi {
        t = 0.5 * (lo + hi);
    }

    // Safeguarded Newton-Raphson on f(t) = two_sided_pvalue(t, df) - tail = 0
    // Derivative f'(t) = -2 * student_t_pdf(t, df)
    for _ in 0..80 {
        let pval = student_t_two_sided_pvalue(t, df)?;
        let diff = pval - tail;
        if diff > 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        if diff.abs() <= 1e-15 * tail.max(1e-15) || (hi - lo) <= 1e-14 * (1.0 + t.abs()) {
            break;
        }
        let pdf = student_t_pdf(t, df)?;
        let candidate = if pdf > 0.0 {
            t + diff / (2.0 * pdf)
        } else {
            0.5 * (lo + hi)
        };
        if candidate > lo && candidate < hi {
            t = candidate;
        } else {
            t = 0.5 * (lo + hi);
        }
    }
    Ok(sign * t)
}

/// Computes a pair of unweighted sample quantiles `(q_lo, q_hi)` in-place with zero allocation
/// using dual `select_nth_unstable_by` partitioning (`tau_lo <= tau_hi`).
pub(crate) fn sample_quantile_pair_in_place(
    values: &mut [f64],
    tau_lo: f64,
    tau_hi: f64,
) -> QregResult<(f64, f64)> {
    if !tau_lo.is_finite() || tau_lo <= 0.0 || tau_lo >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: tau_lo });
    }
    if !tau_hi.is_finite() || tau_hi <= 0.0 || tau_hi >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: tau_hi });
    }
    if values.is_empty() {
        return Err(QregError::InsufficientObservations { n: 0, p: 1 });
    }
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "linalg::sample_quantile_pair_in_place",
                index: idx,
            });
        }
    }
    let n = values.len();
    let r_lo =
        ((tau_lo * (1.0 - 1e-14) * (n as f64)).ceil() as isize).clamp(1, n as isize) as usize - 1;
    let r_hi =
        ((tau_hi * (1.0 - 1e-14) * (n as f64)).ceil() as isize).clamp(1, n as isize) as usize - 1;
    let (idx_lo, idx_hi) = if r_lo <= r_hi {
        (r_lo, r_hi)
    } else {
        (r_hi, r_lo)
    };
    let (_, hi_val, _) = values.select_nth_unstable_by(idx_hi, f64::total_cmp);
    let q_hi = *hi_val;
    let q_lo = if idx_lo == idx_hi {
        q_hi
    } else {
        let (_, lo_val, _) = values[..idx_hi].select_nth_unstable_by(idx_lo, f64::total_cmp);
        *lo_val
    };
    if r_lo <= r_hi {
        Ok((q_lo, q_hi))
    } else {
        Ok((q_hi, q_lo))
    }
}

/// Computes a batch of unweighted sample quantiles at strictly increasing `taus` using a single
/// buffer copy and cascading `select_nth_unstable_by` partitioning (exact parity with `sample_quantile`).
pub(crate) fn sample_quantiles_batch(values: &[f64], taus: &[f64]) -> QregResult<Vec<f64>> {
    if values.is_empty() {
        return Err(QregError::InsufficientObservations { n: 0, p: 1 });
    }
    for &tau in taus {
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(QregError::InvalidQuantile { tau });
        }
    }
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "linalg::sample_quantiles_batch",
                index: idx,
            });
        }
    }
    let mut buf = values.to_vec();
    Ok(sample_quantiles_batch_in_place(&mut buf, taus))
}

/// Extracts quantiles at strictly increasing `taus` in-place from `buf` via cascading
/// `select_nth_unstable_by` (for small grids `<= 64`) or a single `sort_unstable_by`.
pub(crate) fn sample_quantiles_batch_in_place(buf: &mut [f64], taus: &[f64]) -> Vec<f64> {
    let n = buf.len();
    let mut out = Vec::with_capacity(taus.len());
    if taus.is_empty() {
        return out;
    }
    if taus.len() > 64 {
        buf.sort_unstable_by(f64::total_cmp);
        for &tau in taus {
            let idx = ((tau * (1.0 - 1e-14) * (n as f64)).ceil() as isize).clamp(1, n as isize)
                as usize
                - 1;
            out.push(buf[idx]);
        }
        return out;
    }
    let mut start = 0_usize;
    let mut prev_idx = usize::MAX;
    let mut prev_val = 0.0_f64;
    for &tau in taus {
        let idx =
            ((tau * (1.0 - 1e-14) * (n as f64)).ceil() as isize).clamp(1, n as isize) as usize - 1;
        if idx == prev_idx {
            out.push(prev_val);
            continue;
        }
        let rel = idx - start;
        let (_, nth, _) = buf[start..].select_nth_unstable_by(rel, f64::total_cmp);
        let val = *nth;
        out.push(val);
        prev_idx = idx;
        prev_val = val;
        start = idx + 1;
    }
    out
}

/// Exact unweighted sample quantile (left-continuous empirical inverse CDF).
pub fn sample_quantile(values: &[f64], tau: f64) -> QregResult<f64> {
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(QregError::InvalidQuantile { tau });
    }
    if values.is_empty() {
        return Err(QregError::InsufficientObservations { n: 0, p: 1 });
    }
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "linalg::sample_quantile",
                index: idx,
            });
        }
    }
    let mut sorted = values.to_vec();
    let n = sorted.len();
    let rank = ((tau * (1.0 - 1e-14) * (n as f64)).ceil() as isize).clamp(1, n as isize) as usize;
    let idx = rank - 1;
    let (_, nth, _) = sorted.select_nth_unstable_by(idx, f64::total_cmp);
    Ok(*nth)
}

/// Exact weighted left-continuous empirical quantile `inf { v : sum_{v_i <= v} w_i / W >= tau }`.
pub fn weighted_quantile(values: &[f64], weights: &[f64], tau: f64) -> QregResult<f64> {
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(QregError::InvalidQuantile { tau });
    }
    if values.is_empty() {
        return Err(QregError::InsufficientObservations { n: 0, p: 1 });
    }
    if values.len() != weights.len() {
        return Err(QregError::DimensionMismatch {
            context: "linalg::weighted_quantile",
            expected: values.len(),
            got: weights.len(),
        });
    }
    let mut pairs = Vec::with_capacity(values.len());
    let mut total_w = 0.0_f64;
    let mut comp = 0.0_f64;
    for i in 0..values.len() {
        let v = values[i];
        let w = weights[i];
        if !v.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "linalg::weighted_quantile (values)",
                index: i,
            });
        }
        if !w.is_finite() || w <= 0.0 {
            return Err(QregError::InvalidWeight { index: i, value: w });
        }
        pairs.push((v, w));
        let y = w - comp;
        let t = total_w + y;
        comp = (t - total_w) - y;
        total_w = t;
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let target = tau * total_w * (1.0 - 1e-14);
    let mut cum = 0.0_f64;
    let mut c_comp = 0.0_f64;
    let mut last_val = pairs[0].0;
    for &(v, w) in &pairs {
        last_val = v;
        let y = w - c_comp;
        let t = cum + y;
        c_comp = (t - cum) - y;
        cum = t;
        if cum >= target {
            return Ok(v);
        }
    }
    Ok(last_val)
}

/// Upper-tail survival probability (`p`-value) `P(Chi2_df >= x)` for `df > 0`, accurate in far tails.
pub fn chi2_pvalue(x: f64, df: f64) -> QregResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("chi2_pvalue requires df > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "chi2_pvalue",
            index: 0,
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_incomplete_gamma_q(0.5 * df, 0.5 * x)
}

/// Inverse chi-squared CDF `F^{-1}_{Chi2(df)}(p)` for `p in (0, 1)` and `df > 0`, accurate to `< 1e-13`.
pub fn chi2_inv_cdf(p: f64, df: f64) -> QregResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: p });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df",
            reason: format!("chi2_inv_cdf requires df > 0, got {df}"),
        });
    }
    if (df - 2.0).abs() < 1e-14 {
        return Ok(-2.0 * (1.0 - p).ln());
    }

    let a = 0.5 * df;
    let gln = ln_gamma(a)?;

    // Wilson-Hilferty cube-root normal approximation with small-a power fallback
    let z = normal_inv_cdf(p)?;
    let h = 2.0 / (9.0 * df);
    let wh_base = 1.0 - h + z * h.sqrt();
    let mut x = if df > 2.0 && wh_base > 0.15 {
        df * wh_base * wh_base * wh_base
    } else if p < 0.5 {
        let log_arg = (p.ln() + a.ln() + gln) / a;
        2.0 * log_arg.clamp(-230.0, 230.0).exp()
    } else {
        (df + z * (2.0 * df).sqrt()).max(0.5 * df)
    };
    if !x.is_finite() || x <= 0.0 {
        x = df.max(1e-6);
    }

    let use_upper = p > 0.5;
    let q_target = 1.0 - p;

    let eval_err = |val: f64| -> QregResult<f64> {
        if use_upper {
            // Q(a, val/2) - (1 - p) == 0 (monotone decreasing -> negate so increasing in val)
            Ok(q_target - regularized_incomplete_gamma_q(a, 0.5 * val)?)
        } else {
            Ok(regularized_incomplete_gamma_p(a, 0.5 * val)? - p)
        }
    };

    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0);
    while eval_err(hi)? < 0.0 {
        lo = hi;
        hi *= 2.0;
        if hi > 1e200 {
            break;
        }
    }
    let mut probe = x.min(hi);
    if probe > 0.0 && eval_err(probe)? < 0.0 {
        lo = lo.max(probe);
    } else {
        while probe > 1e-300 && eval_err(probe)? > 0.0 {
            hi = probe;
            probe *= 0.5;
        }
        lo = lo.max(probe);
    }
    if x <= lo || x >= hi {
        x = 0.5 * (lo + hi);
    }

    let scale_tol = p.min(q_target).max(1e-15);
    for _ in 0..80 {
        let err = eval_err(x)?;
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if err.abs() <= 1e-14 * scale_tol || (hi - lo) <= 1e-14 * (1.0 + x) {
            break;
        }
        let log_pdf = (a - 1.0) * x.ln() - 0.5 * x - a * std::f64::consts::LN_2 - gln;
        let pdf = log_pdf.exp();
        let cand = if pdf > 0.0 && pdf.is_finite() {
            // Halley correction using f''(x)/f'(x) = (a - 1)/x - 0.5
            let u = err / pdf;
            let ratio = (a - 1.0) / x - 0.5;
            let denom = (1.0 - 0.5 * u * ratio).clamp(0.2, 5.0);
            x - u / denom
        } else {
            0.5 * (lo + hi)
        };
        if cand > lo && cand < hi {
            x = cand;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    Ok(x)
}

/// Inverse regularized incomplete beta function `I_x^{-1}(a, b) = p` for `p in (0, 1)`, `a, b > 0`,
/// accurate to `< 1e-13`.
pub fn regularized_incomplete_beta_inv(p: f64, a: f64, b: f64) -> QregResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: p });
    }
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "a,b",
            reason: format!(
                "regularized_incomplete_beta_inv requires a > 0 and b > 0, got a={a}, b={b}"
            ),
        });
    }
    // Exploit exact symmetry I_x(a, b) = 1 - I_{1-x}(b, a) when p > 0.5
    if p > 0.5 {
        return Ok(1.0 - regularized_incomplete_beta_inv(1.0 - p, b, a)?);
    }

    let lnb = ln_beta(a, b)?;

    // Initial guess (Cran, Martin & Thomas 1977 / Carter normal approximation)
    let mut x = if a >= 1.0 && b >= 1.0 {
        let z = normal_inv_cdf(p)?;
        let al = (z * z - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = (z * (al + h).sqrt() / h)
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnb_r = (b / (a + b)).ln();
        let t1 = (a * lna).exp() / a;
        let t2 = (b * lnb_r).exp() / b;
        let s = t1 + t2;
        if p < t1 / s {
            (a * s * p).powf(1.0 / a)
        } else {
            1.0 - (b * s * (1.0 - p)).powf(1.0 / b)
        }
    };
    x = x.clamp(1e-15, 1.0 - 1e-15);

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..80 {
        let cdf = regularized_incomplete_beta(x, a, b)?;
        let err = cdf - p;
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if err.abs() <= 1e-14 * p.max(1e-15) || (hi - lo) <= 1e-15 * x.max(1e-15) {
            break;
        }
        let log_pdf = (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - lnb;
        let pdf = log_pdf.exp();
        let cand = if pdf > 0.0 && pdf.is_finite() {
            let u = err / pdf;
            let ratio = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
            let denom = (1.0 - 0.5 * u * ratio).clamp(0.2, 5.0);
            x - u / denom
        } else {
            0.5 * (lo + hi)
        };
        if cand > lo && cand < hi {
            x = cand;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    Ok(x.clamp(0.0, 1.0))
}

/// Upper-tail survival probability (`p`-value) `P(F_{df1, df2} >= x)` for Snedecor's `F`.
pub fn f_pvalue(x: f64, df1: f64, df2: f64) -> QregResult<f64> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df1,df2",
            reason: format!("f_pvalue requires df1 > 0 and df2 > 0, got ({df1}, {df2})"),
        });
    }
    if !x.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "f_pvalue",
            index: 0,
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    let ratio = (df1 / df2) * x;
    if !ratio.is_finite() {
        return Ok(0.0);
    }
    let w = 1.0 / (1.0 + ratio);
    regularized_incomplete_beta(w, 0.5 * df2, 0.5 * df1)
}

/// Inverse Snedecor `F` CDF `F^{-1}_{df1, df2}(p)` for `p in (0, 1)`, accurate to `< 1e-12`.
pub fn f_inv_cdf(p: f64, df1: f64, df2: f64) -> QregResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(QregError::InvalidQuantile { tau: p });
    }
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(QregError::InvalidParameter {
            name: "df1,df2",
            reason: format!("f_inv_cdf requires df1 > 0 and df2 > 0, got ({df1}, {df2})"),
        });
    }
    // Use complementary Beta quantile when p > 0.5 to avoid 1 - z cancellation
    if p <= 0.5 {
        let z = regularized_incomplete_beta_inv(p, 0.5 * df1, 0.5 * df2)?;
        Ok((df2 * z) / (df1 * (1.0 - z).max(f64::MIN_POSITIVE)))
    } else {
        let one_minus_z = regularized_incomplete_beta_inv(1.0 - p, 0.5 * df2, 0.5 * df1)?;
        Ok((df2 * (1.0 - one_minus_z)) / (df1 * one_minus_z.max(f64::MIN_POSITIVE)))
    }
}

/// Standard bivariate normal CDF `P(Z_1 <= x, Z_2 <= y)` with correlation `rho in [-1, 1]`,
/// computed via 10-point Gauss–Legendre integration of Genz's (2004) singularity-free
/// trigonometric transformations to `< 1e-14` accuracy.
#[allow(clippy::excessive_precision)]
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> QregResult<f64> {
    if !x.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "bivariate_normal_cdf (x)",
            index: 0,
        });
    }
    if !y.is_finite() {
        return Err(QregError::NonFiniteInput {
            context: "bivariate_normal_cdf (y)",
            index: 1,
        });
    }
    if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(QregError::InvalidParameter {
            name: "rho",
            reason: format!("correlation rho must be finite and in [-1, 1], got {rho}"),
        });
    }
    if rho == 0.0 {
        return Ok(normal_cdf(x) * normal_cdf(y));
    }
    if rho == 1.0 {
        return Ok(normal_cdf(x.min(y)));
    }
    if rho == -1.0 {
        return Ok((normal_cdf(x) + normal_cdf(y) - 1.0).max(0.0));
    }
    if rho < 0.0 {
        let comp = bivariate_normal_cdf(x, -y, -rho)?;
        return Ok((normal_cdf(x) - comp).clamp(0.0, 1.0));
    }

    // Positive half-nodes and weights of 10-point Gauss-Legendre quadrature on [-1, 1]
    const GL_X: [f64; 5] = [
        0.148_874_338_981_631_2,
        0.433_395_394_129_247_2,
        0.679_409_568_299_024_4,
        0.865_063_366_688_984_5,
        0.973_906_528_517_171_7,
    ];
    const GL_W: [f64; 5] = [
        0.295_524_224_714_752_9,
        0.269_266_719_309_996_4,
        0.219_086_362_515_982_0,
        0.149_451_349_150_580_6,
        0.066_671_344_308_688_14,
    ];
    const INV_2PI: f64 = 1.0 / (2.0 * PI);

    if rho < 0.925 {
        let asin_r = rho.asin();
        let x2_plus_y2 = x * x + y * y;
        let two_xy = 2.0 * x * y;
        let eval = |theta: f64| -> f64 {
            let (s, c) = theta.sin_cos();
            let arg = (x2_plus_y2 - two_xy * s) / (2.0 * c * c);
            if arg > 745.0 {
                0.0
            } else {
                (-arg).exp()
            }
        };
        let panel_w = 0.5 * asin_r;
        let mut integral = 0.0_f64;
        for panel in 0..2 {
            let mid = ((panel as f64) + 0.5) * panel_w;
            let half = 0.5 * panel_w;
            for (&gx, &gw) in GL_X.iter().zip(GL_W.iter()) {
                let d = half * gx;
                integral += gw * (eval(mid - d) + eval(mid + d)) * half;
            }
        }
        let val = normal_cdf(x) * normal_cdf(y) + INV_2PI * integral;
        Ok(val.clamp(0.0, 1.0))
    } else {
        let acos_r = rho.acos();
        let diff_sq = (x - y) * (x - y);
        let xy = x * y;
        let eval = |theta: f64| -> f64 {
            let (s, c) = theta.sin_cos();
            let s2 = s * s;
            let term1 = if s2 > 0.0 {
                diff_sq / (2.0 * s2)
            } else if diff_sq == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            let arg = term1 + xy / (1.0 + c);
            if arg > 745.0 {
                0.0
            } else {
                (-arg).exp()
            }
        };
        let panel_w = acos_r / 8.0;
        let mut integral = 0.0_f64;
        for panel in 0..8 {
            let mid = ((panel as f64) + 0.5) * panel_w;
            let half = 0.5 * panel_w;
            for (&gx, &gw) in GL_X.iter().zip(GL_W.iter()) {
                let d = half * gx;
                integral += gw * (eval(mid - d) + eval(mid + d)) * half;
            }
        }
        let val = normal_cdf(x.min(y)) - INV_2PI * integral;
        Ok(val.clamp(0.0, 1.0))
    }
}
