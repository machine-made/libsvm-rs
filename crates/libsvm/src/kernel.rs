// SPDX-License-Identifier: BSD-3-Clause
//! Kernel functions matching the original LIBSVM.
//!
//! Provides both:
//! - Standalone `k_function` for prediction (operates on sparse node slices)
//! - `Kernel` struct for training (precomputes x_square for RBF, stores refs)

use crate::types::{KernelType, SvmNode, SvmParameter};

// ─── Integer power (matches LIBSVM's powi) ─────────────────────────

/// Integer power by squaring. Matches LIBSVM's `powi(base, times)`.
///
/// For negative `times`, returns 1.0 (same as the C code, which only
/// iterates while `t > 0`).
///
/// # Example
///
/// ```
/// use libsvm_rs::kernel::powi;
/// assert_eq!(powi(2.0, 3).to_bits(), 8.0_f64.to_bits());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[inline]
#[must_use]
pub fn powi(base: f64, times: i32) -> f64 {
    let mut tmp = base;
    let mut ret = 1.0;
    let mut t = times;
    // The exponent stays positive. Division and remainder by 2 cannot overflow.
    while t > 0 {
        if t % 2 == 1 {
            ret *= tmp;
        }
        tmp *= tmp;
        t /= 2;
    }
    ret
}

// ─── Sparse dot product ─────────────────────────────────────────────

/// Sparse dot product of two sorted-by-index node slices.
///
/// This is the merge-based O(n+m) algorithm from LIBSVM.
/// The call does not panic.
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// let x = [SvmNode { index: 1, value: 2.0 }];
/// let y = [SvmNode { index: 1, value: 3.0 }];
/// assert_eq!(libsvm_rs::kernel::dot(&x, &y).to_bits(), 6.0_f64.to_bits());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[inline]
#[must_use]
#[expect(
    clippy::comparison_chain,
    reason = "Keep the C branch order for comparison with the original"
)]
pub fn dot(x: &[SvmNode], y: &[SvmNode]) -> f64 {
    let (mut xs, mut ys) = (x.iter(), y.iter());
    let mut sum = 0.0;
    let (Some(mut a), Some(mut b)) = (xs.next(), ys.next()) else {
        return sum;
    };
    loop {
        if a.index == b.index {
            sum += a.value * b.value;
            let (Some(next_a), Some(next_b)) = (xs.next(), ys.next()) else {
                return sum;
            };
            (a, b) = (next_a, next_b);
        } else if a.index > b.index {
            let Some(next) = ys.next() else {
                return sum;
            };
            b = next;
        } else {
            let Some(next) = xs.next() else {
                return sum;
            };
            a = next;
        }
    }
}

/// Add the square of each node in `rest`.
fn add_squares(sum: f64, rest: std::slice::Iter<'_, SvmNode>) -> f64 {
    rest.fold(sum, |sum, node| sum + node.value * node.value)
}

/// Squared Euclidean distance for sparse vectors (used by RBF `k_function`).
///
/// Computes ‖x - y‖² without computing the difference vector.
#[inline]
#[expect(
    clippy::comparison_chain,
    reason = "Keep the C branch order for comparison with the original"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "the count of equal indices is at most the length of either row"
)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "the count of equal indices stays below the row length, so adding 1 cannot overflow"
)]
fn sparse_sq_dist(x: &[SvmNode], y: &[SvmNode]) -> f64 {
    let mut sum = 0.0;
    // Rows without gaps end here. One counter for both rows is faster than two cursors.
    let mut same = 0;
    for (a, b) in x.iter().zip(y) {
        if a.index != b.index {
            break;
        }
        let diff = a.value - b.value;
        sum += diff * diff;
        same += 1;
    }
    let (mut xs, mut ys) = (x[same..].iter(), y[same..].iter());
    let Some(mut a) = xs.next() else {
        return add_squares(sum, ys);
    };
    let Some(mut b) = ys.next() else {
        return add_squares(sum + a.value * a.value, xs);
    };
    loop {
        if a.index == b.index {
            let diff = a.value - b.value;
            sum += diff * diff;
            let Some(next_a) = xs.next() else {
                return add_squares(sum, ys);
            };
            a = next_a;
            let Some(next_b) = ys.next() else {
                return add_squares(sum + a.value * a.value, xs);
            };
            b = next_b;
        } else if a.index > b.index {
            sum += b.value * b.value;
            let Some(next_b) = ys.next() else {
                return add_squares(sum + a.value * a.value, xs);
            };
            b = next_b;
        } else {
            sum += a.value * a.value;
            let Some(next_a) = xs.next() else {
                return add_squares(sum + b.value * b.value, ys);
            };
            a = next_a;
        }
    }
}

// ─── Standalone kernel evaluation ───────────────────────────────────

/// Evaluate the kernel function K(x, y) for the given parameters.
///
/// This is the standalone version used during prediction. Matches
/// LIBSVM's `Kernel::k_function`.
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// let x = [SvmNode { index: 1, value: 2.0 }];
/// let y = [SvmNode { index: 1, value: 3.0 }];
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// assert_eq!(libsvm_rs::kernel::k_function(&x, &y, &param).to_bits(), 6.0_f64.to_bits());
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
// Not inlined, because the RBF kernel took up to 7% more time inside the loop of `predict`.
#[inline(never)]
pub fn k_function(x: &[SvmNode], y: &[SvmNode], param: &SvmParameter) -> f64 {
    match param.kernel_type {
        KernelType::Linear => dot(x, y),
        KernelType::Polynomial => powi(param.gamma * dot(x, y) + param.coef0, param.degree),
        KernelType::Rbf => (-param.gamma * sparse_sq_dist(x, y)).exp(),
        KernelType::Sigmoid => (param.gamma * dot(x, y) + param.coef0).tanh(),
        KernelType::Precomputed => {
            // For precomputed kernels, x[y[0].value as index] gives the value.
            // y[0].value is the column index (1-based SV index).
            //
            // Safety note: `node.value as usize` is a float→usize cast that saturates
            // on out-of-range values (negative or > usize::MAX) — this matches upstream
            // C++ behaviour. `.get()` then maps any out-of-range index to None, and
            // `.map_or(0.0, ...)` returns 0.0 in that case (silent mis-map, no panic).
            // Intentional: check_parameter validates the precomputed kernel at train time;
            // at predict time the model loader validates the 0:serial_number row header.
            y.first()
                .and_then(|node| x.get(node.value as usize))
                .map_or(0.0, |n| n.value)
        }
    }
}

/// Kernel value of two rows with this product, for the kernels that use it.
#[inline]
pub(crate) fn k_from_product(product: f64, param: &SvmParameter) -> f64 {
    match param.kernel_type {
        KernelType::Polynomial => powi(param.gamma * product + param.coef0, param.degree),
        KernelType::Sigmoid => (param.gamma * product + param.coef0).tanh(),
        KernelType::Linear | KernelType::Rbf | KernelType::Precomputed => product,
    }
}

/// RBF kernel value of two rows with this squared distance.
#[inline]
pub(crate) fn k_from_sq_dist(sq_dist: f64, param: &SvmParameter) -> f64 {
    (-param.gamma * sq_dist).exp()
}

// ─── Kernel struct for training ─────────────────────────────────────

/// Kernel evaluator for training. Holds references to the dataset and
/// precomputes `x_square[i] = dot(x[i], x[i])` for RBF kernels.
///
/// Stores `Vec<&'a [SvmNode]>` so that the solver can swap entries
/// during shrinking (mirroring the C++ pointer-array swap trick).
///
/// The `kernel_function` method pointer pattern from C++ is replaced
/// by a match on `kernel_type` — the branch predictor handles this
/// efficiently since the type doesn't change during training.
///
/// # Example
///
/// ```
/// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
/// let x = [SvmNode { index: 1, value: 2.0 }];
/// let y = [SvmNode { index: 1, value: 3.0 }];
/// use libsvm_rs::kernel::Kernel;
/// let rows = vec![x.to_vec(), y.to_vec()];
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let mut kernel = Kernel::new(&rows, &param);
/// assert_eq!(kernel.evaluate(0, 1).to_bits(), 6.0_f64.to_bits());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[expect(clippy::struct_field_names, reason = "Keep the C kernel field names")]
#[derive(Debug)]
pub struct Kernel<'a> {
    x: Vec<&'a [SvmNode]>,
    x_square: Option<Vec<f64>>,
    kernel_type: KernelType,
    degree: i32,
    gamma: f64,
    coef0: f64,
}

impl<'a> Kernel<'a> {
    /// Create a new kernel evaluator for the given dataset and parameters.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// let x = [SvmNode { index: 1, value: 2.0 }];
    /// let y = [SvmNode { index: 1, value: 3.0 }];
    /// use libsvm_rs::kernel::Kernel;
    /// let rows = vec![x.to_vec(), y.to_vec()];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut kernel = Kernel::new(&rows, &param);
    /// assert_eq!(kernel.evaluate(0, 1).to_bits(), 6.0_f64.to_bits());
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    pub fn new(x: &'a [Vec<SvmNode>], param: &SvmParameter) -> Self {
        let x_refs: Vec<&'a [SvmNode]> = x.iter().map(std::vec::Vec::as_slice).collect();
        let x_square = if param.kernel_type == KernelType::Rbf {
            Some(x_refs.iter().map(|xi| dot(xi, xi)).collect())
        } else {
            None
        };

        Self {
            x: x_refs,
            x_square,
            kernel_type: param.kernel_type,
            degree: param.degree,
            gamma: param.gamma,
            coef0: param.coef0,
        }
    }

    /// Evaluate K(x\[i\], x\[j\]) using precomputed data where possible.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the training set.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// let x = [SvmNode { index: 1, value: 2.0 }];
    /// let y = [SvmNode { index: 1, value: 3.0 }];
    /// use libsvm_rs::kernel::Kernel;
    /// let rows = vec![x.to_vec(), y.to_vec()];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut kernel = Kernel::new(&rows, &param);
    /// assert_eq!(kernel.evaluate(0, 1).to_bits(), 6.0_f64.to_bits());
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    #[inline]
    #[must_use]
    #[expect(
        clippy::indexing_slicing,
        reason = "the caller passes indices inside the training set, and the square store has one entry per row"
    )]
    pub fn evaluate(&self, i: usize, j: usize) -> f64 {
        let xi = self.x[i];
        let xj = self.x[j];
        let (sq_i, sq_j) = if let Some(sq) = &self.x_square {
            (Some(sq[i]), Some(sq[j]))
        } else {
            (None, None)
        };
        self.pair(xi, xj, sq_i, sq_j)
    }

    /// Rows in training order.
    #[must_use]
    pub(crate) fn rows(&self) -> &[&'a [SvmNode]] {
        &self.x
    }

    /// Precomputed squared norms for an RBF kernel.
    #[must_use]
    pub(crate) fn squares(&self) -> Option<&[f64]> {
        self.x_square.as_deref()
    }

    /// Estimate the cost of one entry of column `i`, in visited nodes.
    #[cfg(feature = "rayon")]
    pub(crate) fn visits_per_row(&self, i: usize) -> usize {
        match self.kernel_type {
            // One table read, however long the row is.
            KernelType::Precomputed => 1,
            // The constant stands for `exp`, `tanh` or `powi` and the loop around the row.
            _ => self.x.get(i).map_or(0, |row| row.len()).saturating_add(8),
        }
    }

    /// Evaluate one kernel from two rows that the caller already selected.
    ///
    /// `sq_i` and `sq_j` are the precomputed squared norms. `None` selects the sparse distance.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "C truncates the same values at these points"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "C converts the same signed values at these points"
    )]
    pub(crate) fn pair(
        &self,
        xi: &[SvmNode],
        xj: &[SvmNode],
        sq_i: Option<f64>,
        sq_j: Option<f64>,
    ) -> f64 {
        match self.kernel_type {
            KernelType::Linear => dot(xi, xj),
            KernelType::Polynomial => powi(self.gamma * dot(xi, xj) + self.coef0, self.degree),
            KernelType::Rbf => {
                // ‖x_i - x_j‖² = x_sq[i] + x_sq[j] - 2*dot(x_i, x_j)
                let val = if let (Some(left), Some(right)) = (sq_i, sq_j) {
                    left + right - 2.0 * dot(xi, xj)
                } else {
                    sparse_sq_dist(xi, xj)
                };
                (-self.gamma * val).exp()
            }
            KernelType::Sigmoid => (self.gamma * dot(xi, xj) + self.coef0).tanh(),
            // `as usize` saturates when the node value is negative, NaN, or above `usize::MAX`.
            // `get` returns `None` when that index is past the row.
            // `map_or` returns 0.0 for `None`.
            // The read does not panic.
            KernelType::Precomputed => xj
                .first()
                .and_then(|node| xi.get(node.value as usize))
                .map_or(0.0, |n| n.value),
        }
    }

    /// Swap data-point references and precomputed squares at positions i and j.
    ///
    /// Used by `QMatrix` implementations during solver shrinking.
    ///
    /// # Panics
    ///
    /// The call panics when `i` or `j` is outside the training set.
    ///
    /// # Example
    ///
    /// ```
    /// use libsvm_rs::{KernelType, SvmNode, SvmParameter};
    /// let x = [SvmNode { index: 1, value: 2.0 }];
    /// let y = [SvmNode { index: 1, value: 3.0 }];
    /// use libsvm_rs::kernel::Kernel;
    /// let rows = vec![x.to_vec(), y.to_vec()];
    /// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
    /// let mut kernel = Kernel::new(&rows, &param);
    /// kernel.swap_index(0, 1);
    /// assert_eq!(kernel.evaluate(0, 0).to_bits(), 9.0_f64.to_bits());
    /// Ok::<(), libsvm_rs::SvmError>(())
    /// ```
    pub fn swap_index(&mut self, i: usize, j: usize) {
        self.x.swap(i, j);
        if let Some(ref mut sq) = self.x_square {
            sq.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SvmParameter;

    fn make_nodes(pairs: &[(i32, f64)]) -> Vec<SvmNode> {
        pairs
            .iter()
            .map(|&(index, value)| SvmNode { index, value })
            .collect()
    }

    #[test]
    fn powi_basic() {
        assert_eq!(powi(2.0, 10), 1024.0);
        assert_eq!(powi(3.0, 0), 1.0);
        assert_eq!(powi(5.0, 1), 5.0);
        assert!((powi(2.0, 3) - 8.0).abs() < 1e-15);
        // Negative exponent: LIBSVM returns 1.0 (loop doesn't execute)
        assert_eq!(powi(2.0, -1), 1.0);
    }

    #[test]
    fn dot_product() {
        let x = make_nodes(&[(1, 1.0), (3, 2.0), (5, 3.0)]);
        let y = make_nodes(&[(1, 4.0), (2, 5.0), (5, 6.0)]);
        // dot = 1*4 + 3*6 = 4 + 18 = 22
        assert!((dot(&x, &y) - 22.0).abs() < 1e-15);
    }

    /// The two-cursor loops of the C code, which both functions must equal in every bit.
    fn c_loops(x: &[SvmNode], y: &[SvmNode]) -> (f64, f64) {
        let (mut product, mut distance) = (0.0, 0.0);
        let (mut xs, mut ys) = (x.iter().peekable(), y.iter().peekable());
        loop {
            let (a, b) = match (xs.peek(), ys.peek()) {
                (Some(a), Some(b)) if a.index == b.index => (xs.next(), ys.next()),
                (Some(a), Some(b)) if a.index > b.index => (None, ys.next()),
                (Some(_), _) => (xs.next(), None),
                (None, Some(_)) => (None, ys.next()),
                (None, None) => return (product, distance),
            };
            let diff = match (a, b) {
                (Some(a), Some(b)) => {
                    product += a.value * b.value;
                    a.value - b.value
                }
                (one, other) => one.or(other).map_or(0.0, |node| node.value),
            };
            distance += diff * diff;
        }
    }

    #[test]
    fn dot_and_distance_equal_the_c_loops_in_every_bit() {
        let mut state = 7_u64;
        let mut draw = |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % below
        };
        // The gaps of the first row, the gaps of the second row and the rows before the first gap.
        for (gaps_x, gaps_y, dense) in [(0, 0, 0), (5, 0, 0), (0, 5, 0), (5, 5, 0), (5, 5, 8)] {
            for _ in 0..200 {
                let (mut x, mut y) = (Vec::new(), Vec::new());
                let len = i32::try_from(draw(40)).unwrap_or(0);
                for index in 1..=len {
                    for (row, gaps) in [(&mut x, gaps_x), (&mut y, gaps_y)] {
                        if index <= dense || draw(10) >= gaps {
                            let value = f64::from(u32::try_from(draw(1 << 30)).unwrap_or(0)).sin();
                            row.push(SvmNode { index, value });
                        }
                    }
                }
                let (product, distance) = c_loops(&x, &y);
                assert_eq!(dot(&x, &y).to_bits(), product.to_bits());
                assert_eq!(sparse_sq_dist(&x, &y).to_bits(), distance.to_bits());
                y.truncate(y.len() / 2);
                let (product, distance) = c_loops(&x, &y);
                assert_eq!(dot(&x, &y).to_bits(), product.to_bits());
                assert_eq!(sparse_sq_dist(&x, &y).to_bits(), distance.to_bits());
                assert_eq!(
                    sparse_sq_dist(&y, &x).to_bits(),
                    c_loops(&y, &x).1.to_bits()
                );
            }
        }
    }

    #[test]
    fn dot_disjoint() {
        let x = make_nodes(&[(1, 1.0), (3, 2.0)]);
        let y = make_nodes(&[(2, 5.0), (4, 6.0)]);
        assert_eq!(dot(&x, &y), 0.0);
    }

    #[test]
    fn dot_empty() {
        let x = make_nodes(&[]);
        let y = make_nodes(&[(1, 1.0)]);
        assert_eq!(dot(&x, &y), 0.0);
    }

    #[test]
    fn kernel_linear() {
        let x = make_nodes(&[(1, 1.0), (2, 2.0)]);
        let y = make_nodes(&[(1, 3.0), (2, 4.0)]);
        let param = SvmParameter {
            kernel_type: KernelType::Linear,
            ..Default::default()
        };
        assert!((k_function(&x, &y, &param) - 11.0).abs() < 1e-15);
    }

    #[test]
    fn kernel_rbf() {
        let x = make_nodes(&[(1, 1.0), (2, 0.0)]);
        let y = make_nodes(&[(1, 0.0), (2, 1.0)]);
        let param = SvmParameter {
            kernel_type: KernelType::Rbf,
            gamma: 0.5,
            ..Default::default()
        };
        // ‖x-y‖² = 1+1 = 2, K = exp(-0.5 * 2) = exp(-1)
        let expected = (-1.0_f64).exp();
        assert!((k_function(&x, &y, &param) - expected).abs() < 1e-15);
    }

    #[test]
    fn kernel_poly() {
        let x = make_nodes(&[(1, 1.0), (2, 2.0)]);
        let y = make_nodes(&[(1, 3.0), (2, 4.0)]);
        let param = SvmParameter {
            kernel_type: KernelType::Polynomial,
            gamma: 1.0,
            coef0: 1.0,
            degree: 2,
            ..Default::default()
        };
        // (1*1*11 + 1)^2 = 12^2 = 144
        assert!((k_function(&x, &y, &param) - 144.0).abs() < 1e-15);
    }

    #[test]
    fn kernel_sigmoid() {
        let x = make_nodes(&[(1, 1.0)]);
        let y = make_nodes(&[(1, 1.0)]);
        let param = SvmParameter {
            kernel_type: KernelType::Sigmoid,
            gamma: 1.0,
            coef0: 0.0,
            ..Default::default()
        };
        // tanh(1*1 + 0) = tanh(1)
        let expected = 1.0_f64.tanh();
        assert!((k_function(&x, &y, &param) - expected).abs() < 1e-15);
    }

    #[test]
    fn kernel_precomputed() {
        // Precomputed rows use 0:sample_id followed by 1..l kernel values.
        let x = make_nodes(&[(0, 1.0), (1, 1.5), (2, 2.5)]);
        let y = make_nodes(&[(0, 2.0), (1, 1.5), (2, 2.5)]);
        let param = SvmParameter {
            kernel_type: KernelType::Precomputed,
            ..Default::default()
        };

        // y[0].value = 2 => take x[2] => 2.5
        assert!((k_function(&x, &y, &param) - 2.5).abs() < 1e-15);

        let data = vec![x.clone(), y.clone()];
        let kern = Kernel::new(&data, &param);
        // evaluate(0,1) uses column index from row 1 sample id (2)
        assert!((kern.evaluate(0, 1) - 2.5).abs() < 1e-15);
    }

    #[test]
    fn kernel_struct_matches_standalone() {
        let data = vec![
            make_nodes(&[(1, 0.5), (3, -1.0)]),
            make_nodes(&[(1, -0.25), (2, 0.75)]),
            make_nodes(&[(2, 1.0), (3, 0.5)]),
        ];
        let param = SvmParameter {
            kernel_type: KernelType::Rbf,
            gamma: 0.5,
            ..Default::default()
        };

        let kern = Kernel::new(&data, &param);

        // Verify Kernel::evaluate matches k_function for all pairs
        for i in 0..data.len() {
            for j in 0..data.len() {
                let via_struct = kern.evaluate(i, j);
                assert!(data.get(i).is_some());
                assert!(data.get(j).is_some());
                let (Some(left), Some(right)) = (data.get(i), data.get(j)) else {
                    return;
                };
                let via_func = k_function(left, right, &param);
                assert!(
                    (via_struct - via_func).abs() < 1e-15,
                    "mismatch at ({i},{j}): {via_struct} vs {via_func}"
                );
            }
        }
    }

    #[test]
    fn rbf_self_kernel_is_one() {
        let x = make_nodes(&[(1, 3.0), (5, -2.0), (10, 0.7)]);
        let param = SvmParameter {
            kernel_type: KernelType::Rbf,
            gamma: 1.0,
            ..Default::default()
        };
        // K(x, x) = exp(-γ * 0) = 1
        assert!((k_function(&x, &x, &param) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn precomputed_kernel_missing_sample_serial_number_returns_zero() {
        let x = make_nodes(&[(0, 1.0), (1, 2.0)]);
        let y = Vec::new();
        let param = SvmParameter {
            kernel_type: KernelType::Precomputed,
            ..Default::default()
        };
        assert_eq!(k_function(&x, &y, &param), 0.0);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn visits_grow_with_the_row_unless_the_kernel_is_a_table() {
        let rows = vec![
            make_nodes(&[(0, 1.0)]),
            make_nodes(&[(0, 1.0), (1, 2.0), (2, 3.0)]),
        ];
        for (kernel_type, visits) in [
            (KernelType::Precomputed, [1, 1]),
            (KernelType::Rbf, [9, 11]),
        ] {
            let param = SvmParameter {
                kernel_type,
                gamma: 1.0,
                ..SvmParameter::default()
            };
            let kernel = Kernel::new(&rows, &param);
            assert_eq!([0, 1].map(|i| kernel.visits_per_row(i)), visits);
        }
    }
}
