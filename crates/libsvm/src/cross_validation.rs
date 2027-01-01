// SPDX-License-Identifier: BSD-3-Clause
//! Cross-validation for SVM models.
//!
//! Provides stratified cross-validation for classification and simple
//! random-split cross-validation for regression/one-class problems.
//! Matches LIBSVM's `svm_cross_validation` (svm.cpp:2437–2556).

#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "Tests unwrap fixture loading and checked assertions"
    )
)]

use crate::error::SvmError;
use crate::predict::{predict_batch, probability_labels};
use crate::train::{check_training_input, svm_train};
use crate::types::{SvmModel, SvmNode, SvmParameter, SvmProblem, SvmType};
use crate::util::{group_classes, shuffle_range};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Predict the held-out rows of one fold.
fn predict_cv_targets(model: &SvmModel, param: &SvmParameter, rows: &[&[SvmNode]]) -> Vec<f64> {
    if param.probability
        && matches!(param.svm_type, SvmType::CSvc | SvmType::NuSvc)
        && let Some(labels) = probability_labels(model, rows)
    {
        return labels;
    }
    predict_batch(model, rows)
}

fn fold_starts(fold_count: &[usize]) -> Option<Vec<usize>> {
    let capacity = fold_count.len().checked_add(1)?;
    let mut starts = Vec::with_capacity(capacity);
    let mut total = 0usize;
    starts.push(total);
    for &count in fold_count {
        total = total.checked_add(count)?;
        starts.push(total);
    }
    Some(starts)
}

fn is_stratified_cv(param: &SvmParameter, nr_fold: usize, l: usize) -> bool {
    matches!(param.svm_type, SvmType::CSvc | SvmType::NuSvc) && nr_fold < l
}

fn evaluate_fold(
    prob: &SvmProblem,
    param: &SvmParameter,
    perm: &[usize],
    begin: usize,
    end: usize,
) -> Option<Vec<f64>> {
    let l = prob.labels.len();

    // Build sub-problem excluding held-out [begin..end)
    if prob.instances.len() != l || perm.len() != l {
        return None;
    }
    let held_len = end.checked_sub(begin)?;
    let sub_l = l.checked_sub(held_len)?;
    let held = perm.get(begin..end)?;
    let mut sub_labels = Vec::with_capacity(sub_l);
    let mut sub_instances = Vec::with_capacity(sub_l);

    for &pi in perm.get(..begin)? {
        sub_labels.push(*prob.labels.get(pi)?);
        sub_instances.push(prob.instances.get(pi)?.clone());
    }
    for &pi in perm.get(end..l)? {
        sub_labels.push(*prob.labels.get(pi)?);
        sub_instances.push(prob.instances.get(pi)?.clone());
    }

    let subprob = SvmProblem {
        labels: sub_labels,
        instances: sub_instances,
    };

    #[cfg(feature = "rayon")]
    let submodel = crate::in_parallel_fold(|| svm_train(&subprob, param));
    #[cfg(not(feature = "rayon"))]
    let submodel = svm_train(&subprob, param);

    let rows: Vec<&[SvmNode]> = held
        .iter()
        .map(|&i| prob.instances.get(i).map(Vec::as_slice))
        .collect::<Option<_>>()?;
    Some(predict_cv_targets(&submodel, param, &rows))
}

// ─── Public API ──────────────────────────────────────────────────────

/// Perform k-fold cross-validation on an SVM problem.
///
/// Returns a `Vec<f64>` of length `prob.labels.len()` where `target[i]`
/// is the prediction for instance `i` when it was held out.
///
/// - **Classification** (C-SVC, ν-SVC) with `nr_fold < l`: stratified
///   splitting that preserves class ratios across folds.
/// - **Regression / one-class** or `nr_fold == l`: simple random split.
///
/// If `nr_fold > l`, clamps to `l` (leave-one-out).
///
/// ```
/// use libsvm_rs::cross_validation::svm_cross_validation;
/// use libsvm_rs::{KernelType, SvmNode, SvmParameterBuilder, SvmProblem, SvmType};
///
/// let problem = SvmProblem {
///     labels: vec![-1.0, -1.0, 1.0, 1.0],
///     instances: vec![
///         vec![SvmNode { index: 1, value: -2.0 }],
///         vec![SvmNode { index: 1, value: -1.0 }],
///         vec![SvmNode { index: 1, value: 1.0 }],
///         vec![SvmNode { index: 1, value: 2.0 }],
///     ],
/// };
/// let param = SvmParameterBuilder::new()
///     .svm_type(SvmType::CSvc)
///     .kernel_type(KernelType::Linear)
///     .build()?;
///
/// let targets = svm_cross_validation(&problem, &param, 2);
/// assert_eq!(targets.len(), problem.labels.len());
/// # Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[must_use]
/// # Panics
///
/// Panics if row lengths differ, row counts exceed 2^53, fold arithmetic overflows,
/// internal offsets are inconsistent, or training rejects a fold.
///
/// Classification (C-SVC and ν-SVC) also panics when a fold leaves no training rows.
/// That happens with one fold, and when every class has one row and `nr_fold` is below
/// the row count. The message names the fold: `fold 2 of 2 has no training rows; use
/// more folds, up to one per row, or add more rows`.
///
/// [`try_svm_cross_validation`] returns an error instead.
pub fn svm_cross_validation(prob: &SvmProblem, param: &SvmParameter, nr_fold: usize) -> Vec<f64> {
    let targets = checked_cross_validation(prob, param, nr_fold);
    #[expect(
        clippy::expect_used,
        reason = "checked_cross_validation checks problem lengths, fold arithmetic and permutation slices"
    )]
    let targets = targets.expect(
        "cross-validation requires consistent row lengths, fold offsets and at most 2^53 rows; pass one label per instance",
    );
    // checked_cross_validation builds the message with the fold number; this call raises it.
    #[expect(
        clippy::panic,
        reason = "the message names the fold that has no training rows and how to fix it"
    )]
    targets.unwrap_or_else(|message| panic!("{message}"))
}

/// Perform k-fold cross-validation, or say what is wrong with the input.
///
/// The result has the same bits as the result of [`svm_cross_validation`] at the same place in the
/// random stream. An error in the input leaves the random stream as it was.
///
/// A fold can train a ν-SVC model without a meaning, as [`svm_train`] explains. As in C, that fold
/// still gives predictions and no error.
///
/// # Errors
///
/// Returns [`SvmError::InvalidParameter`] for each input that
/// [`try_svm_train`](crate::train::try_svm_train) rejects before it trains, for a number of labels
/// that differs from the number of rows, and for a classification fold without training rows.
///
/// # Example
///
/// ```
/// use libsvm_rs::cross_validation::try_svm_cross_validation;
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// assert_eq!(try_svm_cross_validation(&problem, &param, 2)?.len(), 4);
/// // One fold leaves no rows for training.
/// assert!(try_svm_cross_validation(&problem, &param, 1).is_err());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn try_svm_cross_validation(
    prob: &SvmProblem,
    param: &SvmParameter,
    nr_fold: usize,
) -> Result<Vec<f64>, SvmError> {
    check_training_input(prob, param)?;
    // One-class training accepts any number of labels, and cross-validation does not.
    if prob.labels.len() != prob.instances.len() {
        return Err(SvmError::InvalidParameter(format!(
            "labels length ({}) does not match instance length ({})",
            prob.labels.len(),
            prob.instances.len()
        )));
    }
    checked_cross_validation(prob, param, nr_fold)
        .ok_or_else(|| {
            SvmError::InvalidParameter("fold offsets overflow; use fewer rows or folds".into())
        })?
        .map_err(SvmError::InvalidParameter)
}

/// Returns the first fold that holds every row, so classification training gets none.
///
/// Regression and one-class training accept an empty set, so they never report a fold.
fn first_empty_training_fold(
    param: &SvmParameter,
    fold_start: &[usize],
    rows: usize,
) -> Option<usize> {
    if !matches!(param.svm_type, SvmType::CSvc | SvmType::NuSvc) {
        return None;
    }
    fold_start
        .windows(2)
        .position(|bounds| matches!(bounds, [begin, end] if end.checked_sub(*begin) == Some(rows)))
}

/// The rows in fold order, and the place where each fold starts.
type Folds = (Vec<usize>, Vec<usize>);

/// Share the rows among the folds. Returns `Err` with the first classification fold that holds
/// every row, before it draws a random number.
// The caller has checked row lengths and normalized the fold count.
pub(crate) fn cross_validation_folds(
    labels: &[f64],
    param: &SvmParameter,
    nr_fold: usize,
) -> Option<Result<Folds, usize>> {
    let l = labels.len();
    let mut perm: Vec<usize> = (0..l).collect();
    let fold_start = if is_stratified_cv(param, nr_fold, l) {
        let grouped = group_classes(labels)?;
        let fold_count: Vec<usize> = (0..nr_fold)
            .map(|i| {
                grouped.count.iter().try_fold(0usize, |total, &count| {
                    let begin = i.checked_mul(count)?.checked_div(nr_fold)?;
                    let end = i.checked_add(1)?.checked_mul(count)?.checked_div(nr_fold)?;
                    total.checked_add(end.checked_sub(begin)?)
                })
            })
            .collect::<Option<_>>()?;
        let starts = fold_starts(&fold_count)?;
        if let Some(fold) = first_empty_training_fold(param, &starts, l) {
            return Some(Err(fold));
        }
        let mut index = grouped.perm;
        for (&start, &count) in grouped.start.iter().zip(&grouped.count) {
            shuffle_range(&mut index, start, count)?;
        }
        let mut offsets = vec![0usize; nr_fold];
        for (&start, &count) in grouped.start.iter().zip(&grouped.count) {
            for (i, offset) in offsets.iter_mut().enumerate() {
                let begin = start.checked_add(i.checked_mul(count)?.checked_div(nr_fold)?)?;
                let end = start
                    .checked_add(i.checked_add(1)?.checked_mul(count)?.checked_div(nr_fold)?)?;
                let input = index.get(begin..end)?;
                let out_begin = starts.get(i)?.checked_add(*offset)?;
                let out_end = out_begin.checked_add(input.len())?;
                let output = perm.get_mut(out_begin..out_end)?;
                for (slot, &idx) in output.iter_mut().zip(input) {
                    *slot = idx;
                }
                *offset = offset.checked_add(input.len())?;
            }
        }
        starts
    } else {
        let counts: Vec<usize> = (0..nr_fold)
            .map(|i| {
                let begin = i.checked_mul(l)?.checked_div(nr_fold)?;
                let end = i.checked_add(1)?.checked_mul(l)?.checked_div(nr_fold)?;
                end.checked_sub(begin)
            })
            .collect::<Option<_>>()?;
        let starts = fold_starts(&counts)?;
        if let Some(fold) = first_empty_training_fold(param, &starts, l) {
            return Some(Err(fold));
        }
        shuffle_range(&mut perm, 0, l)?;
        starts
    };
    Some(Ok((perm, fold_start)))
}

/// Returns `None` for inconsistent inputs and `Some(Err(message))` for a classification
/// fold with no training rows. The message is the text of the panic in the caller.
fn checked_cross_validation(
    prob: &SvmProblem,
    param: &SvmParameter,
    mut nr_fold: usize,
) -> Option<Result<Vec<f64>, String>> {
    let l = prob.labels.len();
    if prob.instances.len() != l || l as u128 > (1u128 << 53) {
        return None;
    }
    if l == 0 {
        return Some(Ok(Vec::new()));
    }
    if nr_fold == 0 {
        crate::warn(
            "WARNING: # folds (0) <= 0. Will use # folds = # data instead (i.e., leave-one-out cross validation)\n",
        );
        nr_fold = l;
    }
    if nr_fold > l {
        crate::warn(&format!(
            "WARNING: # folds ({nr_fold}) > # data ({l}). Will use # folds = # data instead (i.e., leave-one-out cross validation)\n"
        ));
        nr_fold = l;
    }
    let (perm, fold_start) = match cross_validation_folds(&prob.labels, param, nr_fold)? {
        Ok(folds) => folds,
        Err(fold) => {
            return Some(Err(format!(
                "fold {} of {nr_fold} has no training rows; use more folds, up to one per row, or add more rows",
                fold.checked_add(1)?
            )));
        }
    };
    let mut target = vec![0.0; l];
    #[cfg(feature = "rayon")]
    if !param.probability {
        let predictions: Vec<Vec<f64>> = fold_start
            .par_windows(2)
            .map(|bounds| {
                let [begin, end] = bounds else {
                    return None;
                };
                evaluate_fold(prob, param, &perm, *begin, *end)
            })
            .collect::<Option<_>>()?;
        let mut output = perm.iter();
        for fold in predictions {
            for prediction in fold {
                *target.get_mut(*output.next()?)? = prediction;
            }
        }
        return Some(Ok(target));
    }
    // Probability training consumes the shared PRNG in fold order.
    for bounds in fold_start.windows(2) {
        let [begin, end] = bounds else {
            return None;
        };
        let predictions = evaluate_fold(prob, param, &perm, *begin, *end)?;
        for (&idx, prediction) in perm.get(*begin..*end)?.iter().zip(predictions) {
            *target.get_mut(idx)? = prediction;
        }
    }
    Some(Ok(target))
}

// ─── Tests ───────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::load_problem;
    use crate::predict::{predict, predict_probability};
    use crate::types::{KernelType, SvmModel, SvmNode};
    use std::path::PathBuf;

    #[test]
    fn fold_starts_rejects_overflow() {
        assert!(fold_starts(&[usize::MAX, 1]).is_none());
        assert_eq!(fold_starts(&[2, 0, 1]), Some(vec![0, 2, 2, 3]));
    }

    #[test]
    fn evaluate_fold_rejects_inconsistent_rows_and_offsets() {
        let mut problem = SvmProblem {
            labels: vec![1.0],
            instances: Vec::new(),
        };
        let param = SvmParameter::default();
        assert!(evaluate_fold(&problem, &param, &[0], 0, 1).is_none());
        problem.instances.push(Vec::new());
        assert!(evaluate_fold(&problem, &param, &[0], 1, 0).is_none());
        assert!(evaluate_fold(&problem, &param, &[0], 0, 2).is_none());
    }

    #[test]
    fn try_cross_validation_rejects_inconsistent_rows() {
        let problem = SvmProblem {
            labels: vec![1.0],
            instances: Vec::new(),
        };
        assert!(checked_cross_validation(&problem, &SvmParameter::default(), 2).is_none());
    }

    fn line_problem(labels: &[f64]) -> SvmProblem {
        SvmProblem {
            labels: labels.to_vec(),
            instances: (0u32..)
                .take(labels.len())
                .map(|i| {
                    vec![SvmNode {
                        index: 1,
                        value: f64::from(i),
                    }]
                })
                .collect(),
        }
    }

    fn linear_param(svm_type: SvmType) -> SvmParameter {
        SvmParameter {
            svm_type,
            kernel_type: KernelType::Linear,
            ..Default::default()
        }
    }

    #[test]
    fn first_empty_training_fold_finds_the_fold_that_holds_every_row() {
        let csvc = linear_param(SvmType::CSvc);
        assert_eq!(first_empty_training_fold(&csvc, &[0, 0, 3], 3), Some(1));
        assert_eq!(first_empty_training_fold(&csvc, &[0, 3], 3), Some(0));
        assert_eq!(first_empty_training_fold(&csvc, &[0, 1, 2, 3], 3), None);
        // Regression and one-class training accept an empty set.
        let svr = linear_param(SvmType::EpsilonSvr);
        assert_eq!(first_empty_training_fold(&svr, &[0, 3], 3), None);
    }

    #[test]
    fn try_cross_validation_names_a_classification_fold_with_no_training_rows() {
        // One row per class: stratified assignment puts every row in the last fold.
        let problem = line_problem(&[1.0, 2.0, 3.0]);
        for svm_type in [SvmType::CSvc, SvmType::NuSvc] {
            let result = checked_cross_validation(&problem, &linear_param(svm_type), 2);
            assert_eq!(
                result,
                Some(Err("fold 2 of 2 has no training rows; use more folds, up to one per row, or add more rows".to_string()))
            );
        }
        // One fold holds every row, whatever the class sizes.
        let problem = line_problem(&[1.0, -1.0, 1.0, -1.0]);
        let result = checked_cross_validation(&problem, &linear_param(SvmType::CSvc), 1);
        assert!(
            matches!(result, Some(Err(message)) if message.starts_with("fold 1 of 1 has no training rows")),
        );
    }

    #[test]
    #[should_panic(expected = "fold 2 of 2 has no training rows; use more folds")]
    fn svm_cross_validation_panics_for_a_classification_fold_with_no_training_rows() {
        let problem = line_problem(&[1.0, 2.0, 3.0]);
        let _ = svm_cross_validation(&problem, &linear_param(SvmType::CSvc), 2);
    }

    #[test]
    fn cross_validation_keeps_leave_one_out_with_distinct_labels() {
        // nr_fold equals the row count, so every fold holds one row and trains on two.
        let problem = line_problem(&[1.0, 2.0, 3.0]);
        let targets = svm_cross_validation(&problem, &linear_param(SvmType::CSvc), 3);
        assert_eq!(targets.len(), 3);
    }

    #[test]
    fn cross_validation_of_regression_still_returns_for_an_empty_training_fold() {
        // Earlier versions panicked for classification and returned values for
        // regression and one-class training on zero rows; those still return values.
        let problem = line_problem(&[1.0]);
        // Training on zero rows gives NaN for regression; the test pins that
        // the value did not change.
        for svm_type in [SvmType::EpsilonSvr, SvmType::NuSvr] {
            let targets = svm_cross_validation(&problem, &linear_param(svm_type), 1);
            assert_eq!(targets.len(), 1);
            assert!(targets.first().unwrap().is_nan());
        }
        let targets = svm_cross_validation(&problem, &linear_param(SvmType::OneClass), 1);
        assert_eq!(targets.len(), 1);
        assert_eq!(targets.first().unwrap().to_bits(), (-1.0_f64).to_bits());
    }

    fn data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data")
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "Predicted labels are the exact class values 1 and -1"
    )]
    fn cross_validation_basic() {
        let labels = vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let instances: Vec<Vec<SvmNode>> = (0..10)
            .map(|i| {
                vec![SvmNode {
                    index: 1,
                    value: f64::from(i) * 0.1,
                }]
            })
            .collect();

        let prob = SvmProblem { labels, instances };
        let param = SvmParameter {
            kernel_type: KernelType::Linear,
            ..Default::default()
        };

        let target = svm_cross_validation(&prob, &param, 5);
        assert_eq!(target.len(), 10);
        for &pred in &target {
            assert!(pred == 1.0 || pred == -1.0);
        }
    }

    #[test]
    #[expect(
        clippy::cast_precision_loss,
        reason = "C converts the same integer counts to double at these points"
    )]
    #[expect(
        clippy::float_cmp,
        reason = "Predicted labels are compared with class labels copied from the input"
    )]
    fn cross_validation_classification() {
        let problem = load_problem(&data_dir().join("heart_scale")).unwrap();
        let param = SvmParameter {
            svm_type: SvmType::CSvc,
            kernel_type: KernelType::Rbf,
            gamma: 1.0 / 13.0,
            c: 1.0,
            cache_size: 100.0,
            eps: 0.001,
            shrinking: true,
            ..Default::default()
        };

        let target = svm_cross_validation(&problem, &param, 5);
        assert_eq!(target.len(), problem.labels.len());

        let correct = target
            .iter()
            .zip(problem.labels.iter())
            .filter(|&(&pred, &label)| pred == label)
            .count();
        let accuracy = correct as f64 / problem.labels.len() as f64;
        assert!(
            accuracy > 0.70,
            "5-fold CV accuracy {:.1}% too low (expected >70%)",
            accuracy * 100.0
        );
    }

    #[test]
    #[expect(
        clippy::cast_precision_loss,
        reason = "C converts the same integer counts to double at these points"
    )]
    fn cross_validation_regression() {
        let problem = load_problem(&data_dir().join("housing_scale")).unwrap();
        let param = SvmParameter {
            svm_type: SvmType::EpsilonSvr,
            kernel_type: KernelType::Rbf,
            gamma: 1.0 / 13.0,
            c: 1.0,
            p: 0.1,
            cache_size: 100.0,
            eps: 0.001,
            shrinking: true,
            ..Default::default()
        };

        let target = svm_cross_validation(&problem, &param, 5);
        assert_eq!(target.len(), problem.labels.len());

        let mse: f64 = target
            .iter()
            .zip(problem.labels.iter())
            .map(|(&pred, &label)| (pred - label).powi(2))
            .sum::<f64>()
            / problem.labels.len() as f64;
        assert!(mse.is_finite(), "MSE is not finite");
        assert!(mse < 500.0, "MSE {mse} too high");
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "Predicted labels are the exact class values 1 and -1"
    )]
    fn cross_validation_zero_folds_clamps_to_leave_one_out() {
        let labels = vec![1.0, -1.0, 1.0, -1.0];
        let instances: Vec<Vec<SvmNode>> = vec![
            vec![SvmNode {
                index: 1,
                value: 1.0,
            }],
            vec![SvmNode {
                index: 1,
                value: -1.0,
            }],
            vec![SvmNode {
                index: 1,
                value: 0.8,
            }],
            vec![SvmNode {
                index: 1,
                value: -0.9,
            }],
        ];
        let prob = SvmProblem { labels, instances };
        let param = SvmParameter {
            svm_type: SvmType::CSvc,
            kernel_type: KernelType::Linear,
            c: 1.0,
            eps: 0.001,
            ..Default::default()
        };

        let target = svm_cross_validation(&prob, &param, 0);
        assert_eq!(target.len(), prob.labels.len());
        for &pred in &target {
            assert!(pred == 1.0 || pred == -1.0);
        }
    }

    #[test]
    fn cross_validation_empty_problem_returns_empty() {
        let prob = SvmProblem {
            labels: Vec::new(),
            instances: Vec::new(),
        };
        let target = svm_cross_validation(&prob, &SvmParameter::default(), 5);
        assert_eq!(target.len(), 0);
    }

    #[test]
    fn predict_cv_targets_use_probability_label_for_classification() {
        let param = SvmParameter {
            svm_type: SvmType::CSvc,
            kernel_type: KernelType::Linear,
            probability: true,
            ..Default::default()
        };
        let model = SvmModel {
            param: param.clone(),
            nr_class: 2,
            sv: vec![
                vec![SvmNode {
                    index: 1,
                    value: 1.0,
                }],
                vec![SvmNode {
                    index: 1,
                    value: 1.0,
                }],
            ],
            sv_coef: vec![vec![1.0, -1.0]],
            rho: vec![-1.0],
            prob_a: vec![1.0],
            prob_b: vec![0.0],
            prob_density_marks: Vec::new(),
            sv_indices: vec![1, 2],
            label: vec![1, -1],
            n_sv: vec![1, 1],
        };
        let x = vec![SvmNode {
            index: 1,
            value: 1.0,
        }];

        let vote_label = predict(&model, &x);
        let (prob_label, _) = predict_probability(&model, &x).unwrap();

        assert_eq!(vote_label, 1.0);
        assert_eq!(prob_label, -1.0);
        assert_eq!(predict_cv_targets(&model, &param, &[&x]), [prob_label]);

        // Five rows on both sides, so that a block runs and the order of the results counts.
        // Labels are small whole numbers, which `f64` holds exactly, so there is no tolerance.
        let rows = [3.0, -3.0, 2.0, -2.0, 1.0].map(|value| vec![SvmNode { index: 1, value }]);
        let mut model = model;
        model.sv_coef = vec![vec![1.0, 1.0]];
        model.rho = vec![0.0];
        let rows = rows.each_ref().map(Vec::as_slice);
        let (up, down) = (
            vec![1.0, -1.0, 1.0, -1.0, 1.0],
            vec![-1.0, 1.0, -1.0, 1.0, -1.0],
        );
        assert_eq!(predict_cv_targets(&model, &param, &rows), down);
        // Without probabilities in the parameters or in the model, the votes decide.
        let without = SvmParameter {
            probability: false,
            ..param.clone()
        };
        assert_eq!(predict_cv_targets(&model, &without, &rows), up);
        model.prob_a.clear();
        assert_eq!(predict_cv_targets(&model, &param, &rows), up);
    }
}
