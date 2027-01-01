// SPDX-License-Identifier: BSD-3-Clause
//! Prediction of many rows in one call.
//!
//! Eight rows form a block. Each support vector meets all rows of a block in one pass, which
//! needs fewer branches than one pass per row. Each row still adds its terms in the order of
//! `k_function`. A feature that a row lacks takes part with the value zero, and adding the zero
//! that it gives does not change a sum. So every result has the bits of the call for one row.

use crate::kernel::{k_from_product, k_from_sq_dist};
use crate::predict::{checked_predict_values, decide, values_per_row};
use crate::types::{KernelType, SvmModel, SvmNode};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Rows of one block.
const LANES: usize = 8;

/// Fewer rows than this are predicted one by one, because a block costs about as much as four rows
/// alone when the rows are short.
const MIN_BLOCK: usize = 4;

/// Highest feature number that a table may hold. The table then takes at most 4 MiB per thread.
const MAX_TABLE_INDEX: usize = (1 << 16) - 1;

/// One value per row of a block.
type Lanes = [f64; LANES];

/// The way to compute the kernel values of a block.
enum Method {
    /// One row at a time: precomputed kernels, and nodes that are not in rising order.
    RowByRow,
    /// Squared distances over the features of the block and of the support vector.
    Distances,
    /// Products over the features of the block and of the support vector.
    Products,
    /// Products with a table of the block that has this many features.
    ProductTable(usize),
}

fn is_rising(row: &[SvmNode]) -> bool {
    row.is_sorted_by(|a, b| a.index < b.index)
}

impl Method {
    fn of(model: &SvmModel, rows: usize) -> Self {
        // Too few rows for a block don't need the look at all support vectors.
        if rows < MIN_BLOCK {
            return Self::RowByRow;
        }
        let rising = model.sv.iter().all(|sv| is_rising(sv));
        match model.param.kernel_type {
            KernelType::Rbf if rising => Self::Distances,
            KernelType::Linear | KernelType::Polynomial | KernelType::Sigmoid
                // A missing feature must give zero, and zero times infinity does not.
                if rising && model.sv.iter().flatten().all(|node| node.value.is_finite()) =>
            {
                let first = model.sv.iter().filter_map(|sv| sv.first()).map(|n| n.index).min();
                let last = model.sv.iter().filter_map(|sv| sv.last()).map(|n| n.index).max();
                let last = last.and_then(|last| usize::try_from(last).ok());
                match last {
                    Some(last) if last <= MAX_TABLE_INDEX && first >= Some(0) => {
                        Self::ProductTable(last.saturating_add(1))
                    }
                    _ => Self::Products,
                }
            }
            _ => Self::RowByRow,
        }
    }
}

/// The features that at least one row of a block has, in rising order, with the values of all rows.
#[derive(Default)]
struct Union {
    features: Vec<(i32, Lanes)>,
}

impl Union {
    fn fill<R: AsRef<[SvmNode]>>(&mut self, block: &[R]) {
        self.features.clear();
        let mut rest: [&[SvmNode]; LANES] = [&[]; LANES];
        for (slot, row) in rest.iter_mut().zip(block) {
            *slot = row.as_ref();
        }
        while let Some(index) = rest
            .iter()
            .filter_map(|row| row.first())
            .map(|n| n.index)
            .min()
        {
            let mut values = [0.0; LANES];
            for (value, row) in values.iter_mut().zip(&mut rest) {
                if let Some((node, tail)) = row.split_first()
                    && node.index == index
                {
                    *value = node.value;
                    *row = tail;
                }
            }
            self.features.push((index, values));
        }
    }

    /// Squared distance between `y` and each row of the block.
    fn sq_dist(&self, y: &[SvmNode]) -> Lanes {
        let mut sums = [0.0; LANES];
        let mut features = self.features.iter();
        let mut next = features.next();
        for node in y {
            while let Some((index, values)) = next
                && *index < node.index
            {
                add_squares(&mut sums, values, 0.0);
                next = features.next();
            }
            match next {
                Some((index, values)) if *index == node.index => {
                    add_squares(&mut sums, values, node.value);
                    next = features.next();
                }
                _ => add_squares(&mut sums, &[0.0; LANES], node.value),
            }
        }
        while let Some((_, values)) = next {
            add_squares(&mut sums, values, 0.0);
            next = features.next();
        }
        sums
    }

    /// Product of `y` and each row of the block.
    fn dot(&self, y: &[SvmNode]) -> Lanes {
        let mut sums = [0.0; LANES];
        let mut features = self.features.iter();
        let mut next = features.next();
        for node in y {
            while let Some((index, _)) = next
                && *index < node.index
            {
                next = features.next();
            }
            let Some((index, values)) = next else {
                break;
            };
            if *index == node.index {
                add_products(&mut sums, values, node.value);
                next = features.next();
            }
        }
        sums
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "a call per feature would hide the loop over the rows"
)]
fn add_squares(sums: &mut Lanes, values: &Lanes, y: f64) {
    for (sum, x) in sums.iter_mut().zip(values) {
        let diff = x - y;
        *sum += diff * diff;
    }
}

#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "a call per feature would hide the loop over the rows"
)]
fn add_products(sums: &mut Lanes, values: &Lanes, y: f64) {
    for (sum, x) in sums.iter_mut().zip(values) {
        *sum += x * y;
    }
}

/// The place of a node in a table, if the table has its feature.
#[inline]
fn place<'t>(table: &'t mut [Lanes], node: &SvmNode) -> Option<&'t mut Lanes> {
    table.get_mut(usize::try_from(node.index).ok()?)
}

/// Product of `y` and each row of the block in `table`.
fn dot_with_table(table: &[Lanes], y: &[SvmNode]) -> Lanes {
    let mut sums = [0.0; LANES];
    for node in y {
        if let Some(values) = usize::try_from(node.index).ok().and_then(|i| table.get(i)) {
            add_products(&mut sums, values, node.value);
        }
    }
    sums
}

/// Predict `rows` on this thread.
fn predict_part<R: AsRef<[SvmNode]>, T>(
    model: &SvmModel,
    method: &Method,
    rows: &[R],
    finish: impl Fn(f64, &[f64]) -> Option<T>,
) -> Option<Vec<T>> {
    let per_row = values_per_row(model)?;
    let mut results = Vec::with_capacity(rows.len());
    let mut one_row = vec![0.0; per_row];
    let mut decisions = vec![[0.0; LANES]; per_row];
    let mut kernels: Vec<Lanes> = Vec::with_capacity(model.sv.len());
    let mut union = Union::default();
    let mut table = match method {
        Method::ProductTable(features) => vec![[0.0; LANES]; *features],
        _ => Vec::new(),
    };

    for block in rows.chunks(LANES) {
        let together = block.len() >= MIN_BLOCK
            && !matches!(method, Method::RowByRow)
            && block.iter().all(|row| is_rising(row.as_ref()));
        if !together {
            for row in block {
                let label = checked_predict_values(model, row.as_ref(), &mut one_row)?;
                results.push(finish(label, &one_row)?);
            }
            continue;
        }

        let param = &model.param;
        kernels.clear();
        match method {
            Method::Distances => {
                union.fill(block);
                kernels.extend(
                    model
                        .sv
                        .iter()
                        .map(|sv| union.sq_dist(sv).map(|d| k_from_sq_dist(d, param))),
                );
            }
            Method::ProductTable(_) => {
                for (lane, row) in block.iter().enumerate() {
                    for node in row.as_ref() {
                        if let Some(value) = place(&mut table, node).and_then(|v| v.get_mut(lane)) {
                            *value = node.value;
                        }
                    }
                }
                kernels.extend(
                    model
                        .sv
                        .iter()
                        .map(|sv| dot_with_table(&table, sv).map(|p| k_from_product(p, param))),
                );
                for node in block.iter().flat_map(AsRef::as_ref) {
                    if let Some(values) = place(&mut table, node) {
                        *values = [0.0; LANES];
                    }
                }
            }
            Method::Products | Method::RowByRow => {
                union.fill(block);
                kernels.extend(
                    model
                        .sv
                        .iter()
                        .map(|sv| union.dot(sv).map(|p| k_from_product(p, param))),
                );
            }
        }

        let labels = decide(model, &kernels, &mut decisions)?;
        for (lane, (label, _)) in labels.into_iter().zip(block).enumerate() {
            for (value, lanes) in one_row.iter_mut().zip(&decisions) {
                *value = *lanes.get(lane)?;
            }
            results.push(finish(label, &one_row)?);
        }
    }
    Some(results)
}

/// Predict `rows` and turn the label and the decision values of each row into one result.
///
/// The return value is `None` when the arrays of the model do not fit together.
pub(crate) fn predict_rows<R: AsRef<[SvmNode]> + Sync, T: Send>(
    model: &SvmModel,
    rows: &[R],
    finish: impl Fn(f64, &[f64]) -> Option<T> + Sync,
) -> Option<Vec<T>> {
    if rows.is_empty() {
        return Some(Vec::new());
    }
    let method = Method::of(model, rows.len());
    #[cfg(feature = "rayon")]
    if let Some(share) = rows_per_thread(model, rows.len()) {
        let parts: Vec<Vec<T>> = rows
            .par_chunks(share)
            .map(|part| predict_part(model, &method, part, &finish))
            .collect::<Option<_>>()?;
        return Some(parts.into_iter().flatten().collect());
    }
    predict_part(model, &method, rows, finish)
}

/// Return the rows for each thread, or `None` when one thread predicts them faster.
#[cfg(feature = "rayon")]
fn rows_per_thread(model: &SvmModel, rows: usize) -> Option<usize> {
    let nodes = model
        .sv
        .iter()
        .fold(0_usize, |sum, sv| sum.saturating_add(sv.len()));
    // A block costs about as much as two rows alone. The constant stands for `exp` or `tanh`.
    let visits = nodes
        .saturating_add(model.sv.len().saturating_mul(8))
        .saturating_mul(2);
    let blocks = crate::qmatrix::shares_of_work(rows.div_ceil(LANES), visits)?;
    Some(blocks.saturating_mul(LANES))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the tests build models that fit together"
)]
mod tests {
    use super::*;
    use crate::predict::{
        predict, predict_batch, predict_probability, predict_probability_batch, predict_values,
        predict_values_batch,
    };
    use crate::types::{SvmParameter, SvmType};

    fn pairs_of(classes: usize) -> usize {
        crate::predict::pair_count(classes).unwrap()
    }

    /// A small generator of repeatable numbers (xorshift).
    struct Numbers(u64);

    impl Numbers {
        fn below(&mut self, limit: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            u32::try_from(self.0 >> 40)
                .unwrap()
                .checked_rem(limit)
                .unwrap()
        }

        fn value(&mut self) -> f64 {
            f64::from(self.below(2001)) / 700.0 - 1.4
        }

        /// Features `first`, `first + step`, ..., each present with `percent`.
        fn row(&mut self, features: u32, percent: u32, first: i32, step: i32) -> Vec<SvmNode> {
            let mut row = Vec::new();
            let mut index = first;
            for _ in 0..features {
                if self.below(100) < percent {
                    // Some values are zero with either sign.
                    let value = match self.below(12) {
                        0 => 0.0,
                        1 => -0.0,
                        _ => self.value(),
                    };
                    row.push(SvmNode { index, value });
                }
                index = index.checked_add(step).unwrap();
            }
            row
        }

        fn model(
            &mut self,
            param: SvmParameter,
            classes: usize,
            sv: Vec<Vec<SvmNode>>,
        ) -> SvmModel {
            let pairs = pairs_of(classes);
            // The first class has two rows, the last one the rest, and the others three.
            let mut left = sv.len();
            let mut n_sv = Vec::new();
            for class in 1..classes {
                let n = if class == 1 { 2 } else { 3 };
                left = left.checked_sub(n).unwrap();
                n_sv.push(n);
            }
            n_sv.push(left);
            let mut values = |n: usize| (0..n).map(|_| self.value()).collect::<Vec<f64>>();
            SvmModel {
                param,
                nr_class: classes,
                sv_coef: (1..classes).map(|_| values(sv.len())).collect(),
                rho: values(pairs),
                prob_a: values(pairs),
                prob_b: values(pairs),
                prob_density_marks: Vec::new(),
                sv_indices: Vec::new(),
                label: [10, -3, 7, 2].into_iter().take(classes).collect(),
                n_sv,
                sv,
            }
        }
    }

    /// Bits of a value. The sign of a "not a number" counts on x86-64, because the tools print it.
    /// Other processors may choose it differently.
    fn bits(value: f64) -> u64 {
        if value.is_nan() && !cfg!(target_arch = "x86_64") {
            f64::NAN.to_bits()
        } else {
            value.to_bits()
        }
    }

    fn all_bits((label, values): &(f64, Vec<f64>)) -> (u64, Vec<u64>) {
        (bits(*label), values.iter().copied().map(bits).collect())
    }

    /// Compare each batch call with the calls for one row, bit for bit.
    fn check(model: &SvmModel, rows: &[Vec<SvmNode>]) {
        let labels = predict_batch(model, rows);
        let values = predict_values_batch(model, rows);
        let probabilities = predict_probability_batch(model, rows);
        assert_eq!(labels.len(), rows.len());
        assert_eq!(values.len(), rows.len());
        for ((row, label), value) in rows.iter().zip(&labels).zip(&values) {
            assert_eq!(bits(*label), bits(predict(model, row)));
            let mut one = vec![0.0; values_per_row(model).unwrap()];
            let label = predict_values(model, row, &mut one);
            assert_eq!(all_bits(value), all_bits(&(label, one)));
        }
        match probabilities {
            None => assert!(
                rows.iter()
                    .all(|row| predict_probability(model, row).is_none())
            ),
            Some(results) => {
                assert_eq!(results.len(), rows.len());
                for (row, result) in rows.iter().zip(&results) {
                    assert_eq!(
                        all_bits(result),
                        all_bits(&predict_probability(model, row).unwrap())
                    );
                }
            }
        }
    }

    fn param(kernel_type: KernelType, svm_type: SvmType) -> SvmParameter {
        SvmParameter {
            svm_type,
            kernel_type,
            gamma: 0.3,
            coef0: 0.1,
            degree: 3,
            ..Default::default()
        }
    }

    const PRODUCT_KERNELS: [KernelType; 3] = [
        KernelType::Linear,
        KernelType::Polynomial,
        KernelType::Sigmoid,
    ];

    #[test]
    fn every_kernel_and_fill_gives_the_bits_of_single_calls() {
        let mut numbers = Numbers(20_261_227);
        for kernel in PRODUCT_KERNELS.into_iter().chain([KernelType::Rbf]) {
            for (features, percent, first, step) in [
                (6, 100, 1, 1),
                (20, 80, 0, 1),
                (60, 10, 1, 7),
                // Features outside the table, and features below zero.
                (12, 60, 65_530, 1),
                (12, 60, -5, 1),
            ] {
                let mut rows = |n: usize| -> Vec<Vec<SvmNode>> {
                    (0..n)
                        .map(|_| numbers.row(features, percent, first, step))
                        .collect()
                };
                let (sv, rows) = (rows(17), rows(29));
                for (svm_type, classes) in [
                    (SvmType::CSvc, 2),
                    (SvmType::NuSvc, 4),
                    (SvmType::EpsilonSvr, 2),
                    (SvmType::OneClass, 2),
                ] {
                    let mut model = numbers.model(param(kernel, svm_type), classes, sv.clone());
                    if svm_type == SvmType::OneClass {
                        model.prob_density_marks = (0_u8..10).map(f64::from).collect();
                    }
                    // Lengths around the block size, so that short last blocks occur too.
                    for n in [0, 1, 3, 4, 8, 11, 12, 29] {
                        check(&model, rows.get(..n).unwrap());
                    }
                }
            }
        }
    }

    #[test]
    fn unusual_rows_and_models_give_the_bits_of_single_calls() {
        let mut numbers = Numbers(7);
        let sv: Vec<_> = (0..9).map(|_| numbers.row(8, 70, 1, 1)).collect();
        let mut rows: Vec<_> = (0..24).map(|_| numbers.row(9, 70, 1, 1)).collect();
        // One block has a row in falling order, the next a repeated feature, the last infinity.
        rows.get_mut(2).unwrap().reverse();
        let first = SvmNode {
            index: 1,
            value: 0.7,
        };
        rows.get_mut(9).unwrap().splice(0..0, [first, first]);
        *rows.get_mut(18).unwrap() = vec![SvmNode {
            index: 2,
            value: f64::INFINITY,
        }];
        for kernel in PRODUCT_KERNELS.into_iter().chain([KernelType::Rbf]) {
            let mut model = numbers.model(param(kernel, SvmType::EpsilonSvr), 2, sv.clone());
            check(&model, &rows);
            model.sv.get_mut(3).unwrap().push(SvmNode {
                index: 9,
                value: f64::INFINITY,
            });
            assert!(matches!(
                Method::of(&model, 8),
                Method::RowByRow | Method::Distances
            ));
            check(&model, &rows);
            model.sv.get_mut(3).unwrap().reverse();
            assert!(matches!(Method::of(&model, 8), Method::RowByRow));
            check(&model, &rows);
        }
    }

    #[test]
    fn a_precomputed_kernel_gives_the_bits_of_single_calls() {
        let mut numbers = Numbers(11);
        let sv = (1_u8..8)
            .map(|i| {
                vec![SvmNode {
                    index: 0,
                    value: f64::from(i),
                }]
            })
            .collect();
        let rows: Vec<_> = (0..13).map(|_| numbers.row(8, 100, 0, 1)).collect();
        let model = numbers.model(param(KernelType::Precomputed, SvmType::CSvc), 3, sv);
        check(&model, &rows);
    }

    #[test]
    fn the_method_follows_the_kernel_and_the_features() {
        let mut numbers = Numbers(3);
        let mut method = |kernel, index| {
            let sv = vec![vec![SvmNode { index, value: 1.0 }]; 3];
            Method::of(&numbers.model(param(kernel, SvmType::OneClass), 2, sv), 4)
        };
        assert!(matches!(method(KernelType::Rbf, 1), Method::Distances));
        assert!(matches!(
            method(KernelType::Linear, 5),
            Method::ProductTable(6)
        ));
        assert!(matches!(
            method(KernelType::Sigmoid, 65_535),
            Method::ProductTable(65_536)
        ));
        assert!(matches!(
            method(KernelType::Polynomial, 65_536),
            Method::Products
        ));
        assert!(matches!(method(KernelType::Linear, -1), Method::Products));
        assert!(matches!(
            method(KernelType::Precomputed, 0),
            Method::RowByRow
        ));
    }

    #[test]
    fn few_rows_and_unordered_nodes_go_row_by_row() {
        let mut numbers = Numbers(17);
        let mut sv: Vec<_> = (0..3).map(|_| numbers.row(3, 100, 1, 1)).collect();
        for kernel in [KernelType::Rbf, KernelType::Linear] {
            let model = numbers.model(param(kernel, SvmType::OneClass), 2, sv.clone());
            assert!(matches!(Method::of(&model, 3), Method::RowByRow));
            assert!(!matches!(Method::of(&model, 4), Method::RowByRow));
        }
        sv.last_mut().unwrap().reverse();
        for kernel in [KernelType::Rbf, KernelType::Linear] {
            let model = numbers.model(param(kernel, SvmType::OneClass), 2, sv.clone());
            assert!(matches!(Method::of(&model, 4), Method::RowByRow));
        }
    }

    #[test]
    fn a_model_that_does_not_fit_together_gives_nothing() {
        let mut numbers = Numbers(5);
        let sv = (0..6).map(|_| numbers.row(4, 100, 1, 1)).collect();
        let rows: Vec<_> = (0..9).map(|_| numbers.row(4, 100, 1, 1)).collect();
        let mut model = numbers.model(param(KernelType::Rbf, SvmType::CSvc), 3, sv);
        model.rho.pop();
        assert!(predict_rows(&model, &rows, |label, _| Some(label)).is_none());
        assert_eq!(predict_batch::<Vec<SvmNode>>(&model, &[]).len(), 0);
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn a_large_batch_is_split_into_whole_blocks() {
        let mut numbers = Numbers(13);
        let sv: Vec<_> = (0..200).map(|_| numbers.row(20, 80, 1, 1)).collect();
        let rows: Vec<_> = (0..501).map(|_| numbers.row(20, 80, 1, 1)).collect();
        let model = numbers.model(param(KernelType::Rbf, SvmType::CSvc), 3, sv);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            let share = rows_per_thread(&model, rows.len()).unwrap();
            assert_eq!(share.checked_rem(LANES), Some(0));
            assert!(share < rows.len());
            assert_eq!(rows_per_thread(&model, 8), None);
            check(&model, &rows);
        });
    }
}
