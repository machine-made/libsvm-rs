// SPDX-License-Identifier: BSD-3-Clause
//! Q matrix implementations for the SMO solver.
//!
//! The Q matrix encodes the quadratic form in the SVM dual problem:
//! `Q[i][j] = y[i] * y[j] * K(x[i], x[j])` for classification,
//! or just `K(i,j)` for one-class, or a signed/indexed variant for SVR.
//!
//! Each implementation wraps a `Kernel` and a `Cache`, providing the
//! `QMatrix` trait that the solver consumes.

use crate::cache::{Cache, Qfloat};
use crate::kernel::Kernel;
use crate::types::{SvmNode, SvmParameter};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Smallest share of a kernel column for one worker, in node visits. A smaller share costs more
/// to hand over than to compute.
#[cfg(feature = "rayon")]
const MIN_SHARE: usize = 32_768;

/// Return the rows per worker, or `None` when one thread computes the column faster.
///
/// `workers` is called only for a column that is large enough for two shares. Asking rayon for its
/// number of threads starts its global pool, and a small problem must not do that.
#[cfg(feature = "rayon")]
fn rows_per_worker(
    rows: usize,
    visits_per_row: usize,
    workers: impl FnOnce() -> usize,
) -> Option<usize> {
    // One row cannot be split, however long it is.
    let shares = (rows.saturating_mul(visits_per_row) / MIN_SHARE).min(rows);
    if shares < 2 {
        return None;
    }
    let parts = shares.min(workers());
    (parts >= 2).then(|| rows.div_ceil(parts))
}

/// Return the rows per thread of the current pool, or `None` when one thread is faster or when this
/// thread already works on one of several folds.
#[cfg(feature = "rayon")]
pub(crate) fn shares_of_work(rows: usize, visits_per_row: usize) -> Option<usize> {
    rows_per_worker(rows, visits_per_row, || {
        if crate::inside_parallel_fold() {
            1
        } else {
            rayon::current_num_threads()
        }
    })
}

/// Compute the tail of column `i`, which begins at row `start`, on several threads.
///
/// `fill` gets a part of the tail and the row where the part begins. Each entry depends on its own
/// row only, so the split cannot change a bit.
///
/// The return value is `false` when one thread computes the tail faster. The tail then stays as it
/// is, and the caller fills it with the same code as a build without the `rayon` feature.
#[cfg(feature = "rayon")]
fn fill_on_threads(
    tail: &mut [Qfloat],
    start: usize,
    i: usize,
    kernel: &Kernel<'_>,
    fill: impl Fn(&mut [Qfloat], usize) + Sync,
) -> bool {
    let Some(share) = shares_of_work(tail.len(), kernel.visits_per_row(i)) else {
        return false;
    };
    split(tail, start, share, fill);
    true
}

/// Fill each part of `share` rows on a worker. A function of its own keeps this code out of the
/// path that small columns take.
#[cfg(feature = "rayon")]
#[inline(never)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "each part begins inside the column, so its row number fits"
)]
fn split(
    tail: &mut [Qfloat],
    start: usize,
    share: usize,
    fill: impl Fn(&mut [Qfloat], usize) + Sync,
) {
    tail.par_chunks_mut(share)
        .enumerate()
        .for_each(|(k, part)| fill(part, start + k * share));
}

/// Fill a part of a label-scaled kernel column, from row `start`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "with the rayon feature a second caller would turn this into a call, and small columns would take longer"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "C truncates the same values at these points"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "the caller passes a column inside the training set and a tail inside that column"
)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "the part lies inside the column, so its end fits"
)]
fn fill_labeled(part: &mut [Qfloat], start: usize, i: usize, y: &[i8], kernel: &Kernel<'_>) {
    let end = start + part.len();
    let yi = f64::from(y[i]);
    let rows = kernel.rows();
    let xi = rows[i];
    let x_tail = &rows[start..end];
    let y_tail = &y[start..end];
    if let Some(sq) = kernel.squares() {
        let sq_i = sq[i];
        let sq_tail = &sq[start..end];
        for (((slot, &yj), xj), &sq_j) in part.iter_mut().zip(y_tail).zip(x_tail).zip(sq_tail) {
            let kval = kernel.pair(xi, xj, Some(sq_i), Some(sq_j));
            *slot = (yi * f64::from(yj) * kval) as Qfloat;
        }
        return;
    }
    for ((slot, &yj), xj) in part.iter_mut().zip(y_tail).zip(x_tail) {
        let kval = kernel.pair(xi, xj, None, None);
        *slot = (yi * f64::from(yj) * kval) as Qfloat;
    }
}

/// Fill a part of a plain kernel column, from row `start`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "with the rayon feature a second caller would turn this into a call, and small columns would take longer"
)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "C truncates the same values at these points"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "the caller passes a column inside the training set and a tail inside that column"
)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "the part lies inside the column, so its end fits"
)]
fn fill_plain(part: &mut [Qfloat], start: usize, i: usize, kernel: &Kernel<'_>) {
    let end = start + part.len();
    let rows = kernel.rows();
    let xi = rows[i];
    let x_tail = &rows[start..end];
    if let Some(sq) = kernel.squares() {
        let sq_i = sq[i];
        let sq_tail = &sq[start..end];
        for ((slot, xj), &sq_j) in part.iter_mut().zip(x_tail).zip(sq_tail) {
            *slot = kernel.pair(xi, xj, Some(sq_i), Some(sq_j)) as Qfloat;
        }
        return;
    }
    for (slot, xj) in part.iter_mut().zip(x_tail) {
        *slot = kernel.pair(xi, xj, None, None) as Qfloat;
    }
}

/// Trait for Q matrix access used by the SMO solver.
///
/// Takes `&mut self` because `get_q` mutates the internal cache.
/// The solver owns `Box<dyn QMatrix>` and copies row data into its
/// own buffers to avoid lifetime issues.
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// use libsvm_rs::qmatrix::{OneClassQ, QMatrix};
/// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
///                 vec![SvmNode { index: 1, value: 3.0 }]];
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let mut q = OneClassQ::new(&rows, &param);
/// let matrix: &mut dyn QMatrix = &mut q;
/// assert_eq!(matrix.get_q(0, 2).len(), 2);
/// assert_eq!(matrix.get_qd().len(), 2);
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub trait QMatrix {
    /// Get column `i` of the Q matrix, with at least `len` elements.
    ///
    /// # Panics
    ///
    /// The call panics when `i` is outside the stored column count.
    /// The call panics when `len` is longer than that count.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// use libsvm_rs::qmatrix::{OneClassQ, QMatrix};
    /// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
    ///                 vec![SvmNode { index: 1, value: 3.0 }]];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut q = OneClassQ::new(&rows, &param);
    /// assert_eq!(q.get_q(0, 2), &[4.0_f32, 6.0_f32]);
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    fn get_q(&mut self, i: usize, len: usize) -> &[Qfloat];

    /// Get the diagonal of Q: `QD[i] = Q[i][i]`.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// use libsvm_rs::qmatrix::{OneClassQ, QMatrix};
    /// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
    ///                 vec![SvmNode { index: 1, value: 3.0 }]];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut q = OneClassQ::new(&rows, &param);
    /// assert_eq!(q.get_qd(), &[4.0, 9.0]);
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    fn get_qd(&self) -> &[f64];

    /// Swap indices i and j in all internal data structures.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the stored column count.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// use libsvm_rs::qmatrix::{OneClassQ, QMatrix};
    /// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
    ///                 vec![SvmNode { index: 1, value: 3.0 }]];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut q = OneClassQ::new(&rows, &param);
    /// q.swap_index(0, 1);
    /// assert_eq!(q.get_qd(), &[9.0, 4.0]);
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    fn swap_index(&mut self, i: usize, j: usize);
}

// ─── SVC_Q ──────────────────────────────────────────────────────────

/// Q matrix for C-SVC and ν-SVC classification.
///
/// `Q[i][j] = y[i] * y[j] * K(x[i], x[j])` stored as `Qfloat` (f32).
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// use libsvm_rs::qmatrix::{SvcQ, QMatrix};
/// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
///                 vec![SvmNode { index: 1, value: 3.0 }]];
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let mut q = SvcQ::new(&rows, &param, &[-1, 1]);
/// assert_eq!(q.get_q(0, 2), &[4.0_f32, -6.0_f32]);
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[derive(Debug)]
pub struct SvcQ<'a> {
    kernel: Kernel<'a>,
    cache: Cache,
    y: Vec<i8>,
    qd: Vec<f64>,
}

impl<'a> SvcQ<'a> {
    /// Build the classification Q matrix used by LIBSVM's `SVC_Q` helper.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// use libsvm_rs::qmatrix::{SvcQ, QMatrix};
    /// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
    ///                 vec![SvmNode { index: 1, value: 3.0 }]];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut q = SvcQ::new(&rows, &param, &[-1, 1]);
    /// assert_eq!(q.get_q(0, 2), &[4.0_f32, -6.0_f32]);
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "C truncates the same values at these points"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "C converts the same signed values at these points"
    )]
    pub fn new(x: &'a [Vec<SvmNode>], param: &SvmParameter, y: &[i8]) -> Self {
        let l = x.len();
        let kernel = Kernel::new(x, param);
        // `cache_size` is in MB; multiply by 1048576 to convert to bytes.
        // The float→usize cast saturates on overflow; Cache::new clamps the
        // resulting byte count to a safe internal limit. check_parameter is
        // expected to have validated cache_size > 0 before we get here, but
        // even if bypassed the cast and Cache::new prevent any panic.
        let cache = Cache::new(l, (param.cache_size * 1_048_576.0) as usize);
        let qd: Vec<f64> = (0..l).map(|i| kernel.evaluate(i, i)).collect();
        let y = y.to_vec();
        Self {
            kernel,
            cache,
            y,
            qd,
        }
    }
}

impl QMatrix for SvcQ<'_> {
    /// Get column `i` of the Q matrix, with at least `len` elements.
    ///
    /// # Panics
    ///
    /// The call panics when `i` is outside the training set.
    /// The call panics when `len` is longer than the training set.
    fn get_q(&mut self, i: usize, len: usize) -> &[Qfloat] {
        let (kernel, y) = (&self.kernel, &self.y);
        self.cache.get_filled(i, len, |tail, start| {
            #[cfg(feature = "rayon")]
            if fill_on_threads(tail, start, i, kernel, |part, first| {
                fill_labeled(part, first, i, y, kernel);
            }) {
                return;
            }
            fill_labeled(tail, start, i, y, kernel);
        })
    }

    fn get_qd(&self) -> &[f64] {
        &self.qd
    }

    /// Swap indices `i` and `j` in all internal data structures.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the training set.
    fn swap_index(&mut self, i: usize, j: usize) {
        self.cache.swap_index(i, j);
        self.kernel.swap_index(i, j);
        self.y.swap(i, j);
        self.qd.swap(i, j);
    }
}

// ─── ONE_CLASS_Q ────────────────────────────────────────────────────

/// Q matrix for one-class SVM.
///
/// `Q[i][j] = K(x[i], x[j])` — no label scaling.
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// use libsvm_rs::qmatrix::{OneClassQ, QMatrix};
/// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
///                 vec![SvmNode { index: 1, value: 3.0 }]];
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let mut q = OneClassQ::new(&rows, &param);
/// assert_eq!(q.get_q(0, 2), &[4.0_f32, 6.0_f32]);
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[derive(Debug)]
pub struct OneClassQ<'a> {
    kernel: Kernel<'a>,
    cache: Cache,
    qd: Vec<f64>,
}

impl<'a> OneClassQ<'a> {
    /// Build the one-class Q matrix used by LIBSVM's `ONE_CLASS_Q` helper.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// use libsvm_rs::qmatrix::{OneClassQ, QMatrix};
    /// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
    ///                 vec![SvmNode { index: 1, value: 3.0 }]];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut q = OneClassQ::new(&rows, &param);
    /// assert_eq!(q.get_q(0, 2), &[4.0_f32, 6.0_f32]);
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "C truncates the same values at these points"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "C converts the same signed values at these points"
    )]
    pub fn new(x: &'a [Vec<SvmNode>], param: &SvmParameter) -> Self {
        let l = x.len();
        let kernel = Kernel::new(x, param);
        // See SvcQ::new for the cache_size cast note (saturating float→usize, Cache clamps).
        let cache = Cache::new(l, (param.cache_size * 1_048_576.0) as usize);
        let qd: Vec<f64> = (0..l).map(|i| kernel.evaluate(i, i)).collect();
        Self { kernel, cache, qd }
    }
}

impl QMatrix for OneClassQ<'_> {
    /// Get column `i` of the Q matrix, with at least `len` elements.
    ///
    /// # Panics
    ///
    /// The call panics when `i` is outside the training set.
    /// The call panics when `len` is longer than the training set.
    fn get_q(&mut self, i: usize, len: usize) -> &[Qfloat] {
        let kernel = &self.kernel;
        self.cache.get_filled(i, len, |tail, start| {
            #[cfg(feature = "rayon")]
            if fill_on_threads(tail, start, i, kernel, |part, first| {
                fill_plain(part, first, i, kernel);
            }) {
                return;
            }
            fill_plain(tail, start, i, kernel);
        })
    }

    fn get_qd(&self) -> &[f64] {
        &self.qd
    }

    /// Swap indices `i` and `j` in all internal data structures.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the training set.
    fn swap_index(&mut self, i: usize, j: usize) {
        self.cache.swap_index(i, j);
        self.kernel.swap_index(i, j);
        self.qd.swap(i, j);
    }
}

// ─── SVR_Q ──────────────────────────────────────────────────────────

/// Q matrix for ε-SVR and ν-SVR regression.
///
/// The regression dual has 2l variables (`α_i`^+ and `α_i`^-).
/// The underlying kernel cache stores only l rows of actual kernel
/// evaluations; `get_q` reorders/signs them into a double-buffered output.
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// use libsvm_rs::qmatrix::{SvrQ, QMatrix};
/// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
///                 vec![SvmNode { index: 1, value: 3.0 }]];
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let mut q = SvrQ::new(&rows, &param);
/// assert_eq!(q.get_q(0, 2), &[4.0_f32, 6.0_f32]);
/// assert_eq!(q.get_qd().len(), 4); // Two dual variables per input row.
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[derive(Debug)]
pub struct SvrQ<'a> {
    kernel: Kernel<'a>,
    cache: Cache,
    /// Number of original data points.
    l: usize,
    /// Sign of each of the 2l variables: +1 for first l, -1 for second l.
    sign: Vec<i8>,
    /// Maps each of the 2l indices to the original data index [0..l).
    index: Vec<usize>,
    /// Diagonal of the 2l×2l Q matrix.
    qd: Vec<f64>,
    /// Double buffer for returning Q rows (solver may hold two simultaneously).
    buffer: [Vec<Qfloat>; 2],
    /// Toggle between the two buffers.
    next_buffer: usize,
}

impl<'a> SvrQ<'a> {
    /// Build the regression Q matrix used by LIBSVM's `SVR_Q` helper.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// use libsvm_rs::qmatrix::{SvrQ, QMatrix};
    /// let rows = vec![vec![SvmNode { index: 1, value: 2.0 }],
    ///                 vec![SvmNode { index: 1, value: 3.0 }]];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut q = SvrQ::new(&rows, &param);
    /// assert_eq!(q.get_q(0, 2), &[4.0_f32, 6.0_f32]);
    /// assert_eq!(q.get_qd().len(), 4); // Two dual variables per input row.
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "C truncates the same values at these points"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "C converts the same signed values at these points"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "each column index stays below the doubled row count allocated above"
    )]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "the row vector is already allocated, so twice its length and each smaller sum stay in range"
    )]
    pub fn new(x: &'a [Vec<SvmNode>], param: &SvmParameter) -> Self {
        let l = x.len();
        let kernel = Kernel::new(x, param);
        // See SvcQ::new for the cache_size cast note (saturating float→usize, Cache clamps).
        let cache = Cache::new(l, (param.cache_size * 1_048_576.0) as usize);

        let l2 = l * 2;
        let mut sign = vec![0i8; l2];
        let mut index = vec![0usize; l2];
        let mut qd = vec![0.0f64; l2];

        for k in 0..l {
            let hi = k + l;
            sign[k] = 1;
            sign[hi] = -1;
            index[k] = k;
            index[hi] = k;
            let kk = kernel.evaluate(k, k);
            qd[k] = kk;
            qd[hi] = kk;
        }

        let buffer = [vec![0.0; l2], vec![0.0; l2]];

        Self {
            kernel,
            cache,
            l,
            sign,
            index,
            qd,
            buffer,
            next_buffer: 0,
        }
    }
}

impl QMatrix for SvrQ<'_> {
    /// Get column `i` of the Q matrix, with at least `len` elements.
    ///
    /// # Panics
    ///
    /// The call panics when `i` is outside the doubled training set.
    /// The call panics when `len` is longer than that set.
    #[expect(
        clippy::indexing_slicing,
        reason = "the caller stays inside the doubled training set, and each stored index stays inside the kernel row"
    )]
    fn get_q(&mut self, i: usize, len: usize) -> &[Qfloat] {
        let real_i = self.index[i];
        let n = self.l;

        // Fetch (or fill) the full kernel row for the real data index.
        let kernel = &self.kernel;
        let data = self.cache.get_filled(real_i, n, |tail, start| {
            #[cfg(feature = "rayon")]
            if fill_on_threads(tail, start, real_i, kernel, |part, first| {
                fill_plain(part, first, real_i, kernel);
            }) {
                return;
            }
            fill_plain(tail, start, real_i, kernel);
        });

        // Each stored index stays below `n`.
        // `new` writes `k`, and swap only exchanges those values.
        let buf_idx = self.next_buffer;
        self.next_buffer ^= 1;
        let si = f32::from(self.sign[i]);
        let sign = &self.sign[..len];
        let index = &self.index[..len];
        let buf = &mut self.buffer[buf_idx][..len];
        for (slot, (&sign_j, &idx)) in buf.iter_mut().zip(sign.iter().zip(index)) {
            *slot = si * f32::from(sign_j) * data[idx];
        }
        &self.buffer[buf_idx][..len]
    }

    fn get_qd(&self) -> &[f64] {
        &self.qd
    }

    /// Swap indices `i` and `j` in all internal data structures.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the doubled training set.
    fn swap_index(&mut self, i: usize, j: usize) {
        self.sign.swap(i, j);
        self.index.swap(i, j);
        self.qd.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{KernelType, SvmNode, SvmParameter};

    fn make_nodes(pairs: &[(i32, f64)]) -> Vec<SvmNode> {
        pairs
            .iter()
            .map(|&(i, v)| SvmNode { index: i, value: v })
            .collect()
    }

    #[cfg(feature = "rayon")]
    #[test]
    #[expect(clippy::unwrap_used, reason = "a pool of three threads can start")]
    fn a_large_tail_is_filled_on_threads_and_a_small_one_is_left() {
        let x = vec![make_nodes(&[(1, 1.0), (2, 2.0)]); 40_000];
        let kernel = Kernel::new(&x, &SvmParameter::default());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            let mut tail = vec![0.0; 39_990];
            let calls = std::sync::atomic::AtomicUsize::new(0);
            // Each entry gets the number of its row. `f32` holds these numbers exactly, so the
            // comparison has no tolerance.
            let fill = |part: &mut [Qfloat], first: usize| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for (value, row) in part.iter_mut().zip(first..) {
                    *value = f32::from(u16::try_from(row).unwrap());
                }
            };
            assert!(fill_on_threads(&mut tail, 10, 0, &kernel, fill));
            assert_eq!(tail, (10_u16..40_000).map(f32::from).collect::<Vec<_>>());
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 3);
            let mut tail = [0.0; 20];
            assert!(!fill_on_threads(&mut tail, 10, 0, &kernel, fill));
            assert_eq!(tail, [0.0; 20]);
        });
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn only_a_column_with_enough_work_is_split() {
        // heart_scale: 270 rows of about 13 nodes stay on one thread and never ask for workers.
        assert_eq!(rows_per_worker(270, 21, || unreachable!()), None);
        assert_eq!(rows_per_worker(0, 0, || unreachable!()), None);
        // One share and a small rest are not worth a split.
        assert_eq!(rows_per_worker(209, 158, || unreachable!()), None);
        assert_eq!(rows_per_worker(1, 1_000_000, || unreachable!()), None);
        assert_eq!(rows_per_worker(2, 1_000_000, || 4), Some(1));
        assert_eq!(rows_per_worker(415, 158, || 4), Some(208));
        assert_eq!(rows_per_worker(700, 158, || 4), Some(234));
        assert_eq!(rows_per_worker(100_000, 158, || 4), Some(25_000));
        assert_eq!(rows_per_worker(100_000, 158, || 1), None);
        assert_eq!(rows_per_worker(100_000, 158, || 0), None);
    }

    #[test]
    fn a_caught_panic_leaves_no_unfilled_column() {
        let rows: Vec<Vec<SvmNode>> = [2.0, 3.0]
            .map(|value| vec![SvmNode { index: 1, value }])
            .into();
        let param = SvmParameter {
            kernel_type: KernelType::Linear,
            ..Default::default()
        };
        let matrices: [(Box<dyn QMatrix>, [f32; 2]); 2] = [
            (Box::new(SvcQ::new(&rows, &param, &[-1, 1])), [4.0, -6.0]),
            (Box::new(OneClassQ::new(&rows, &param)), [4.0, 6.0]),
        ];
        for (mut q, column) in matrices {
            // The third row does not exist, so the call panics while it fills the column.
            let call = std::panic::AssertUnwindSafe(|| q.get_q(0, 3).len());
            assert!(std::panic::catch_unwind(call).is_err());
            // Exact, with a tolerance of zero: products of small whole numbers have no rounding.
            assert_eq!(q.get_q(0, 2), column);
        }
    }

    fn copy_prefix(dest: &mut [f32], src: &[f32], n: usize) {
        let Some(head) = dest.get_mut(..n) else {
            assert!(dest.len() >= n);
            return;
        };
        let Some(row) = src.get(..n) else {
            assert!(src.len() >= n);
            return;
        };
        head.copy_from_slice(row);
    }

    fn entry(matrix: &[Vec<f32>], i: usize, j: usize) -> f32 {
        let Some(row) = matrix.get(i) else {
            assert!(matrix.len() > i);
            return 0.0;
        };
        let Some(&value) = row.get(j) else {
            assert!(row.len() > j);
            return 0.0;
        };
        value
    }

    fn at(row: &[f32], j: usize) -> f32 {
        let Some(&value) = row.get(j) else {
            assert!(row.len() > j);
            return 0.0;
        };
        value
    }

    fn default_rbf_param() -> SvmParameter {
        SvmParameter {
            kernel_type: KernelType::Rbf,
            gamma: 0.5,
            cache_size: 1.0,
            ..Default::default()
        }
    }

    #[test]
    fn svc_q_diagonal_equals_one_for_rbf() {
        let data = vec![
            make_nodes(&[(1, 1.0), (2, 0.0)]),
            make_nodes(&[(1, 0.0), (2, 1.0)]),
        ];
        let y = vec![1i8, -1i8];
        let param = default_rbf_param();
        let q = SvcQ::new(&data, &param, &y);
        // K(x,x) = 1 for RBF, QD[i] = y[i]*y[i]*1 = 1
        for &d in q.get_qd() {
            assert!((d - 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn svc_q_symmetry_and_sign() {
        let data = vec![
            make_nodes(&[(1, 1.0)]),
            make_nodes(&[(1, 2.0)]),
            make_nodes(&[(1, 3.0)]),
        ];
        let y = vec![1i8, -1i8, 1i8];
        let param = default_rbf_param();
        let mut q = SvcQ::new(&data, &param, &y);
        let l = data.len();

        // Collect full matrix
        let mut matrix = vec![vec![0.0f32; l]; l];
        for i in 0..l {
            let row = q.get_q(i, l).to_vec();
            let Some(dest) = matrix.get_mut(i) else {
                assert!(matrix.len() > i);
                return;
            };
            copy_prefix(dest, &row, l);
        }

        // Check symmetry
        for i in 0..l {
            for j in 0..l {
                let left = entry(&matrix, i, j);
                let right = entry(&matrix, j, i);
                assert!(
                    (left - right).abs() < 1e-6,
                    "Q[{i},{j}]={left} != Q[{j},{i}]={right}"
                );
            }
        }

        // Check sign: Q[0][1] should be negative (y[0]*y[1] = -1)
        assert!(entry(&matrix, 0, 1) < 0.0);
        // Q[0][2] should be positive (y[0]*y[2] = +1)
        assert!(entry(&matrix, 0, 2) > 0.0);
    }

    #[test]
    fn one_class_q_no_sign_scaling() {
        let data = vec![make_nodes(&[(1, 1.0)]), make_nodes(&[(1, 2.0)])];
        let param = default_rbf_param();
        let mut q = OneClassQ::new(&data, &param);

        let row = q.get_q(0, 2);
        // All values should be positive (kernel values are always positive for RBF)
        assert!(at(row, 0) > 0.0);
        assert!(at(row, 1) > 0.0);
        // Diagonal should be 1.0
        assert!((at(row, 0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn svr_q_double_buffer() {
        let data = vec![make_nodes(&[(1, 1.0)]), make_nodes(&[(1, 2.0)])];
        let param = default_rbf_param();
        let mut q = SvrQ::new(&data, &param);
        let l2 = data.len().saturating_mul(2); // 4

        // Get two rows — they use different buffers
        let row0 = q.get_q(0, l2).to_vec();
        let row1 = q.get_q(1, l2).to_vec();

        // Row 0: sign[0]=+1, index[0]=0 → K(0, index[j]) * sign[0] * sign[j]
        // Row 1: sign[1]=+1, index[1]=1 → K(1, index[j]) * sign[1] * sign[j]
        // Both should have non-zero entries
        assert!(row0.iter().any(|&v| v != 0.0));
        assert!(row1.iter().any(|&v| v != 0.0));

        // For index 0 (sign +1) and index 2 (sign -1, real_idx 0):
        // Q[0][2] = sign[0]*sign[2]*K(0,0) = 1*(-1)*1 = -1
        let q02 = at(&row0, 2);
        assert!((q02 - (-1.0)).abs() < 1e-6, "Q[0][2] = {q02}");
    }
}
