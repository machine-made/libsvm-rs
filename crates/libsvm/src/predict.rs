// SPDX-License-Identifier: BSD-3-Clause
//! Prediction functions matching the original LIBSVM.
//!
//! Provides `predict`, `predict_values`, and `predict_probability` for
//! all SVM types:
//! - Classification (C-SVC, ν-SVC): one-vs-one voting + optional probability
//! - One-class SVM: sign of decision value + optional density probability
//! - Regression (ε-SVR, ν-SVR): continuous output

#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "Tests unwrap fixture loading and checked assertions"
    )
)]

use crate::batch::predict_rows;
use crate::error::SvmError;
use crate::io::validate_model_content;
use crate::kernel::k_function;
use crate::probability::{multiclass_probability, predict_one_class_probability, sigmoid_predict};
use crate::types::{SvmModel, SvmNode, SvmType};

/// Compute decision values and return the predicted label/value.
///
/// For classification, `dec_values` receives `nr_class * (nr_class - 1) / 2`
/// pairwise decision values. For regression/one-class, a single value.
///
/// Returns the predicted label (classification) or function value (regression).
///
/// Matches LIBSVM's `svm_predict_values`.
/// # Panics
///
/// Panics if model arrays are inconsistent, class counts overflow, or the decision buffer is too short.
///
/// [`try_predict_values`] returns an error instead.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::{KernelType, SvmParameter, SvmType};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = libsvm_rs::train::svm_train(&problem, &param);
/// let mut decisions = [0.0];
/// let sample = [libsvm_rs::SvmNode { index: 1, value: 1.5 }];
/// let label = libsvm_rs::predict::predict_values(&model, &sample, &mut decisions);
/// assert_eq!(label.to_bits(), 1.0_f64.to_bits());
/// assert!(decisions.iter().all(|value| value.is_finite()));
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn predict_values(model: &SvmModel, x: &[SvmNode], dec_values: &mut [f64]) -> f64 {
    let value = checked_predict_values(model, x, dec_values);
    #[expect(
        clippy::expect_used,
        reason = "checked_predict_values checks model slices, pair counts and the decision buffer"
    )]
    value.expect("prediction requires consistent model arrays and a sufficient decision buffer; give dec_values one slot per class pair and match n_sv to the support vectors")
}

/// Compute the decision values and the label of one row.
pub(crate) fn checked_predict_values(
    model: &SvmModel,
    x: &[SvmNode],
    dec_values: &mut [f64],
) -> Option<f64> {
    // Regression and one-class need each kernel value once, so this path does not store them.
    if !matches!(model.param.svm_type, SvmType::CSvc | SvmType::NuSvc) {
        let coefs = model.sv_coef.first()?.get(..model.sv.len())?;
        let mut sum = 0.0;
        for (&coef, sv) in coefs.iter().zip(&model.sv) {
            sum += coef * k_function(x, sv, &model.param);
        }
        sum -= model.rho.first()?;
        *dec_values.first_mut()? = sum;
        return Some(one_value_label(model.param.svm_type, sum));
    }

    let kernels: Vec<[f64; 1]> = model
        .sv
        .iter()
        .map(|sv| [k_function(x, sv, &model.param)])
        .collect();
    let (dec_values, _) = dec_values.as_chunks_mut::<1>();
    let [label] = decide(model, &kernels, dec_values)?;
    Some(label)
}

/// Label of a row that has one decision value: its side for one-class, the value for regression.
#[inline]
fn one_value_label(svm_type: SvmType, sum: f64) -> f64 {
    match svm_type {
        SvmType::OneClass if sum > 0.0 => 1.0,
        SvmType::OneClass => -1.0,
        _ => sum,
    }
}

/// Add `coef * kernel` for each support vector to the sum of each row.
#[inline]
fn add_weighted<const N: usize>(sums: &mut [f64; N], coefs: &[f64], kernels: &[[f64; N]]) {
    for (&coef, kernel) in coefs.iter().zip(kernels) {
        for (sum, value) in sums.iter_mut().zip(kernel) {
            *sum += coef * value;
        }
    }
}

/// Turn the kernel values of `N` rows into their decision values and labels.
///
/// `kernels` has one entry per support vector and `dec_values` one per decision value. The return
/// value is `None` when the arrays of the model do not fit together.
pub(crate) fn decide<const N: usize>(
    model: &SvmModel,
    kernels: &[[f64; N]],
    dec_values: &mut [[f64; N]],
) -> Option<[f64; N]> {
    match model.param.svm_type {
        SvmType::OneClass | SvmType::EpsilonSvr | SvmType::NuSvr => {
            let mut sums = [0.0; N];
            add_weighted(
                &mut sums,
                model.sv_coef.first()?.get(..kernels.len())?,
                kernels,
            );
            let rho = model.rho.first()?;
            let sums = sums.map(|sum| sum - rho);
            *dec_values.first_mut()? = sums;
            Some(sums.map(|sum| one_value_label(model.param.svm_type, sum)))
        }
        SvmType::CSvc | SvmType::NuSvc => {
            let nr_class = model.nr_class;
            let counts = model.n_sv.get(..nr_class)?;
            let labels = model.label.get(..nr_class)?;
            let mut start = vec![0usize; nr_class];
            let mut cumulative = 0usize;
            for (slot, &n) in start.iter_mut().zip(counts) {
                *slot = cumulative;
                cumulative = cumulative.checked_add(n)?;
            }
            if cumulative != kernels.len() || nr_class == 0 {
                return None;
            }
            let pairs = pair_count(nr_class)?;
            let mut rhos = model.rho.get(..pairs)?.iter();
            let mut outputs = dec_values.get_mut(..pairs)?.iter_mut();
            let mut vote = vec![[0usize; N]; nr_class];
            for i in 0..nr_class {
                for j in i.checked_add(1)?..nr_class {
                    let si = *start.get(i)?;
                    let sj = *start.get(j)?;
                    let end_i = si.checked_add(*counts.get(i)?)?;
                    let end_j = sj.checked_add(*counts.get(j)?)?;
                    let coef1 = model.sv_coef.get(j.checked_sub(1)?)?.get(si..end_i)?;
                    let coef2 = model.sv_coef.get(i)?.get(sj..end_j)?;
                    let mut sums = [0.0; N];
                    add_weighted(&mut sums, coef1, kernels.get(si..end_i)?);
                    add_weighted(&mut sums, coef2, kernels.get(sj..end_j)?);
                    let rho = rhos.next()?;
                    let sums = sums.map(|sum| sum - rho);
                    *outputs.next()? = sums;
                    for (row, sum) in sums.into_iter().enumerate() {
                        let winner = if sum > 0.0 { i } else { j };
                        let votes = vote.get_mut(winner)?.get_mut(row)?;
                        *votes = votes.checked_add(1)?;
                    }
                }
            }

            // Each row gets the first class with most votes.
            let mut most_votes = *vote.first()?;
            let mut winners = [f64::from(*labels.first()?); N];
            for (votes, &label) in vote.iter().zip(labels).skip(1) {
                for ((count, most), winner) in votes.iter().zip(&mut most_votes).zip(&mut winners) {
                    if count > most {
                        *most = *count;
                        *winner = f64::from(label);
                    }
                }
            }
            Some(winners)
        }
    }
}

/// Predict the label/value for a single instance.
///
/// Convenience wrapper around `predict_values` that allocates the
/// decision values buffer internally. Matches LIBSVM's `svm_predict`.
///
/// ```
/// use libsvm_rs::predict::predict;
/// use libsvm_rs::train::svm_train;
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
/// let model = svm_train(&problem, &param);
///
/// assert_eq!(predict(&model, &[SvmNode { index: 1, value: 1.5 }]), 1.0);
/// # Ok::<(), libsvm_rs::SvmError>(())
/// ```
/// # Panics
///
/// Panics if model arrays are inconsistent or class pair counts overflow.
///
/// [`try_predict`] returns an error instead.
#[must_use]
pub fn predict(model: &SvmModel, x: &[SvmNode]) -> f64 {
    let value = checked_predict(model, x);
    #[expect(
        clippy::expect_used,
        reason = "checked_predict checks class pair arithmetic and delegates model slice checks"
    )]
    value.expect("prediction requires consistent model arrays and representable class pair counts; load the model with load_model or make nr_class, rho, n_sv and sv_coef agree")
}

pub(crate) fn pair_count(classes: usize) -> Option<usize> {
    Some(classes.checked_mul(classes.checked_sub(1)?)? / 2)
}

/// Number of decision values of one row.
pub(crate) fn values_per_row(model: &SvmModel) -> Option<usize> {
    match model.param.svm_type {
        SvmType::OneClass | SvmType::EpsilonSvr | SvmType::NuSvr => Some(1),
        // Every pair has its own rho. The callers reserve this many values, so a class count that
        // the arrays do not back must not reach them.
        SvmType::CSvc | SvmType::NuSvc => {
            pair_count(model.nr_class).filter(|&pairs| pairs <= model.rho.len())
        }
    }
}

fn checked_predict(model: &SvmModel, x: &[SvmNode]) -> Option<f64> {
    let mut dec_values = vec![0.0; values_per_row(model)?];
    checked_predict_values(model, x, &mut dec_values)
}

/// Predict with probability estimates.
///
/// Returns `Some((label, probs))` where `probs[i]` is the estimated
/// probability of class `model.label[i]`. Returns `None` when the
/// model was not trained with probability support.
///
/// - **C-SVC / ν-SVC**: requires `model.prob_a` and `model.prob_b`.
///   Uses Platt scaling on pairwise decision values, then
///   `multiclass_probability` for k > 2.
/// - **One-class**: requires `model.prob_density_marks`.
///   Returns `[p, 1-p]` via density-mark lookup.
/// - **SVR**: probability prediction is not supported (returns `None`).
///
/// Matches LIBSVM's `svm_predict_probability`.
/// # Panics
///
/// Panics if a probability model has inconsistent arrays or class pair counts overflow.
///
/// [`try_predict_probability`] returns an error instead.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::{KernelType, SvmParameter, SvmType};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter {
///     kernel_type: KernelType::Linear,
///     probability: true,
///     ..Default::default()
/// };
/// let model = libsvm_rs::train::svm_train(&problem, &param);
/// let sample = [libsvm_rs::SvmNode { index: 1, value: 1.5 }];
/// let (_, probabilities) = libsvm_rs::predict::predict_probability(&model, &sample)
///     .ok_or(libsvm_rs::SvmError::InvalidParameter("missing probabilities".into()))?;
/// assert_eq!(probabilities.len(), 2);
/// assert!(probabilities.iter().all(|p| (0.0..=1.0).contains(p)));
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[must_use]
pub fn predict_probability(model: &SvmModel, x: &[SvmNode]) -> Option<(f64, Vec<f64>)> {
    let value = checked_predict_probability(model, x);
    #[expect(clippy::expect_used, reason = "checked_predict_probability checks probability arrays, pair counts and model slices")]
    value.expect("probability prediction requires consistent model arrays and representable class pair counts; make prob_a, prob_b, rho and n_sv agree with nr_class")
}

/// How a model gives probabilities.
enum ProbabilityMethod {
    /// The model has one class.
    OnlyClass,
    /// A sigmoid for each pair of classes.
    Pairs,
    /// Density marks of a one-class model.
    Density,
}

fn probability_method(model: &SvmModel) -> Option<ProbabilityMethod> {
    match model.param.svm_type {
        _ if model.is_single_class_probability() => Some(ProbabilityMethod::OnlyClass),
        SvmType::CSvc | SvmType::NuSvc if !model.prob_a.is_empty() && !model.prob_b.is_empty() => {
            Some(ProbabilityMethod::Pairs)
        }
        SvmType::OneClass if !model.prob_density_marks.is_empty() => {
            Some(ProbabilityMethod::Density)
        }
        _ => None,
    }
}

const PROBABILITY_ARRAYS: &str = "inconsistent probability model arrays or class pair counts; give prob_a and prob_b one value per class pair";

fn checked_predict_probability(
    model: &SvmModel,
    x: &[SvmNode],
) -> Result<Option<(f64, Vec<f64>)>, &'static str> {
    let Some(method) = probability_method(model) else {
        return Ok(None);
    };
    (|| {
        if matches!(method, ProbabilityMethod::OnlyClass) {
            return only_class(model);
        }
        let mut dec_values = vec![0.0; values_per_row(model)?];
        let label = checked_predict_values(model, x, &mut dec_values)?;
        probabilities(model, &method, label, &dec_values)
    })()
    .map(Some)
    .ok_or(PROBABILITY_ARRAYS)
}

/// Predict the label of each row from its probabilities, or return `None` without them.
pub(crate) fn probability_labels<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    rows: &[R],
) -> Option<Vec<f64>> {
    let method = probability_method(model)?;
    predict_rows(model, rows, |label, values| {
        probabilities(model, &method, label, values).map(|(label, _)| label)
    })
}

/// Label and probabilities of each row.
fn probability_rows<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    method: &ProbabilityMethod,
    rows: &[R],
) -> Option<Vec<(f64, Vec<f64>)>> {
    if matches!(method, ProbabilityMethod::OnlyClass) {
        return rows.iter().map(|_| only_class(model)).collect();
    }
    predict_rows(model, rows, |label, values| {
        probabilities(model, method, label, values)
    })
}

/// Label and probability of a model with one class.
fn only_class(model: &SvmModel) -> Option<(f64, Vec<f64>)> {
    Some((f64::from(*model.label.first()?), vec![1.0]))
}

/// Turn the decision values of one row into its label and probabilities.
fn probabilities(
    model: &SvmModel,
    method: &ProbabilityMethod,
    label: f64,
    dec_values: &[f64],
) -> Option<(f64, Vec<f64>)> {
    match method {
        ProbabilityMethod::OnlyClass => only_class(model),
        ProbabilityMethod::Pairs => pair_probabilities(model, dec_values),
        ProbabilityMethod::Density => {
            let p = predict_one_class_probability(&model.prob_density_marks, *dec_values.first()?);
            Some((label, vec![p, 1.0 - p]))
        }
    }
}

fn pair_probabilities(model: &SvmModel, dec_values: &[f64]) -> Option<(f64, Vec<f64>)> {
    let nr_class = model.nr_class;
    let n_pairs = pair_count(nr_class)?;
    let min_prob = 1e-7;

    // Build pairwise probability matrix
    let mut pairwise = vec![vec![0.0; nr_class]; nr_class];
    let parameters = model
        .prob_a
        .get(..n_pairs)?
        .iter()
        .zip(model.prob_b.get(..n_pairs)?);
    let mut values = dec_values.iter().zip(parameters);
    for i in 0..nr_class {
        let next = i.checked_add(1)?;
        let (before, after) = pairwise.split_at_mut_checked(next)?;
        let row_i = before.last_mut()?;
        for (slot, row_j) in row_i.get_mut(next..)?.iter_mut().zip(after) {
            let (&decision, (&a, &b)) = values.next()?;
            let p = sigmoid_predict(decision, a, b)
                .max(min_prob)
                .min(1.0 - min_prob);
            *slot = p;
            // pairwise has nr_class columns per row, and i is below nr_class.
            #[expect(
                clippy::indexing_slicing,
                reason = "pairwise is allocated as nr_class by nr_class; i is below nr_class"
            )]
            let opposite = &mut row_j[i];
            *opposite = 1.0 - p;
        }
    }

    let mut prob_estimates = vec![0.0; nr_class];
    if nr_class == 2 {
        let [first, second] = prob_estimates.as_mut_slice() else {
            return None;
        };
        *first = *pairwise.first()?.get(1)?;
        *second = *pairwise.get(1)?.first()?;
    } else {
        multiclass_probability(nr_class, &pairwise, &mut prob_estimates);
    }

    // Find class with highest probability
    let mut best = 0;
    let mut best_value = *prob_estimates.first()?;
    for (i, &value) in prob_estimates.iter().enumerate().skip(1) {
        if value > best_value {
            best = i;
            best_value = value;
        }
    }
    Some((f64::from(*model.label.get(best)?), prob_estimates))
}

/// Predict many rows in one call.
///
/// The result has one label or function value for each row. Every value has the same bits as the
/// result of [`predict`]. The call computes eight rows at a time, which takes less time than eight
/// calls for one row. With the `rayon` feature, a large call also uses several threads.
///
/// Rows whose nodes are not in rising order of the index, and rows for a precomputed kernel, are
/// predicted one at a time.
///
/// # Panics
///
/// Panics if model arrays are inconsistent or class pair counts overflow. Zero rows never panic.
///
/// [`try_predict_batch`] returns an error instead.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::{predict, predict_batch};
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = libsvm_rs::train::svm_train(&problem, &param);
/// let labels = predict_batch(&model, &problem.instances);
/// assert_eq!(labels, problem.labels);
/// for (row, label) in problem.instances.iter().zip(&labels) {
///     assert_eq!(predict(&model, row).to_bits(), label.to_bits());
/// }
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[must_use]
pub fn predict_batch<R: AsRef<[SvmNode]> + Sync>(model: &SvmModel, rows: &[R]) -> Vec<f64> {
    let labels = predict_rows(model, rows, |label, _| Some(label));
    #[expect(
        clippy::expect_used,
        reason = "predict_rows checks model slices and pair counts"
    )]
    labels.expect("prediction requires consistent model arrays and representable class pair counts; load the model with load_model or make nr_class, rho, n_sv and sv_coef agree")
}

/// Predict many rows in one call, with their decision values.
///
/// The result has one pair for each row: the label or function value, and the decision values in
/// the order of [`predict_values`]. All bits are the same as in calls for one row. See
/// [`predict_batch`] for the speed.
///
/// # Panics
///
/// Panics if model arrays are inconsistent or class pair counts overflow. Zero rows never panic.
///
/// [`try_predict_values_batch`] returns an error instead.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::predict_values_batch;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = libsvm_rs::train::svm_train(&problem, &param);
/// for (label, decisions) in predict_values_batch(&model, &problem.instances) {
///     // The model has two classes, so each row has one decision value.
///     assert_eq!(decisions.len(), 1);
///     assert!(label.abs() == 1.0);
/// }
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[must_use]
pub fn predict_values_batch<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    rows: &[R],
) -> Vec<(f64, Vec<f64>)> {
    let values = predict_rows(model, rows, |label, values| Some((label, values.to_vec())));
    #[expect(
        clippy::expect_used,
        reason = "predict_rows checks model slices and pair counts"
    )]
    values.expect("prediction requires consistent model arrays and representable class pair counts; load the model with load_model or make nr_class, rho, n_sv and sv_coef agree")
}

/// Predict many rows in one call, with probability estimates.
///
/// The result has one pair for each row, with the same bits as [`predict_probability`]. It is
/// `None` when the model has no probability support. See [`predict_batch`] for the speed.
///
/// # Panics
///
/// Panics if a probability model has inconsistent arrays or class pair counts overflow. Zero rows
/// never panic.
///
/// [`try_predict_probability_batch`] returns an error instead.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::predict_probability_batch;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter {
///     kernel_type: KernelType::Linear,
///     probability: true,
///     ..Default::default()
/// };
/// let model = libsvm_rs::train::svm_train(&problem, &param);
/// let rows = predict_probability_batch(&model, &problem.instances)
///     .ok_or(libsvm_rs::SvmError::InvalidParameter("missing probabilities".into()))?;
/// assert_eq!(rows.len(), 4);
/// assert!(rows.iter().all(|(_, probabilities)| probabilities.len() == 2));
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[must_use]
pub fn predict_probability_batch<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    rows: &[R],
) -> Option<Vec<(f64, Vec<f64>)>> {
    let method = probability_method(model)?;
    let results = probability_rows(model, &method, rows);
    #[expect(
        clippy::expect_used,
        reason = "predict_rows and probabilities check probability arrays, pair counts and model slices"
    )]
    Some(results.expect("probability prediction requires consistent model arrays and representable class pair counts; make prob_a, prob_b, rho and n_sv agree with nr_class"))
}

// ─── Calls that return an error ──────────────────────────────────────

/// Say why the arrays of a model do not fit together.
fn model_error(model: &SvmModel) -> SvmError {
    match validate_model_content(model) {
        Err(error) => error,
        Ok(()) => SvmError::ModelFormatError(
            "the model arrays do not fit together; load the model with load_model".into(),
        ),
    }
}

/// Predict the label or value of one row, or say what is wrong with the model.
///
/// The value has the same bits as the result of [`predict`]. The check of the model takes no extra
/// pass over the support vectors.
///
/// # Errors
///
/// Returns [`SvmError::ModelFormatError`] where [`predict`] panics: the arrays of the model do not
/// fit together. A model from training or from a loader never gives this error.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::try_predict;
/// use libsvm_rs::train::try_svm_train;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let mut model = try_svm_train(&problem, &param)?;
/// assert_eq!(try_predict(&model, &problem.instances[3])?, 1.0);
/// model.rho.clear();
/// assert!(try_predict(&model, &problem.instances[3]).is_err());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn try_predict(model: &SvmModel, x: &[SvmNode]) -> Result<f64, SvmError> {
    checked_predict(model, x).ok_or_else(|| model_error(model))
}

/// Compute the decision values and the label of one row, or say what is wrong.
///
/// All values have the same bits as the results of [`predict_values`]. After an error,
/// `dec_values` can hold some of the new values.
///
/// # Errors
///
/// Returns [`SvmError::InvalidParameter`] when `dec_values` is too short, and
/// [`SvmError::ModelFormatError`] when the arrays of the model do not fit together.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::try_predict_values;
/// use libsvm_rs::train::try_svm_train;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = try_svm_train(&problem, &param)?;
/// let mut decisions = [0.0];
/// assert_eq!(try_predict_values(&model, &problem.instances[3], &mut decisions)?, 1.0);
/// assert!(try_predict_values(&model, &problem.instances[3], &mut []).is_err());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn try_predict_values(
    model: &SvmModel,
    x: &[SvmNode],
    dec_values: &mut [f64],
) -> Result<f64, SvmError> {
    let needed = values_per_row(model).ok_or_else(|| model_error(model))?;
    if dec_values.len() < needed {
        return Err(SvmError::InvalidParameter(format!(
            "dec_values has length {}, but this model needs {needed}, one per class pair",
            dec_values.len()
        )));
    }
    checked_predict_values(model, x, dec_values).ok_or_else(|| model_error(model))
}

/// Predict one row with probability estimates, or say what is wrong with the model.
///
/// The result has the same bits as the result of [`predict_probability`]. It is `Ok(None)` when
/// the model has no probability support.
///
/// # Errors
///
/// Returns [`SvmError::ModelFormatError`] when the arrays of the model do not fit together.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::try_predict_probability;
/// use libsvm_rs::train::try_svm_train;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = try_svm_train(&problem, &param)?;
/// // This model was trained without probability estimates.
/// assert!(try_predict_probability(&model, &problem.instances[0])?.is_none());
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn try_predict_probability(
    model: &SvmModel,
    x: &[SvmNode],
) -> Result<Option<(f64, Vec<f64>)>, SvmError> {
    checked_predict_probability(model, x).map_err(|_| model_error(model))
}

/// Predict many rows in one call, or say what is wrong with the model.
///
/// The result has the same bits as the result of [`predict_batch`], and takes the same time.
///
/// # Errors
///
/// Returns [`SvmError::ModelFormatError`] when the arrays of the model do not fit together. Zero
/// rows never give an error.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::try_predict_batch;
/// use libsvm_rs::train::try_svm_train;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = try_svm_train(&problem, &param)?;
/// assert_eq!(try_predict_batch(&model, &problem.instances)?, problem.labels);
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn try_predict_batch<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    rows: &[R],
) -> Result<Vec<f64>, SvmError> {
    predict_rows(model, rows, |label, _| Some(label)).ok_or_else(|| model_error(model))
}

/// Predict many rows in one call with their decision values, or say what is wrong with the model.
///
/// The result has the same bits as the result of [`predict_values_batch`].
///
/// # Errors
///
/// Returns [`SvmError::ModelFormatError`] when the arrays of the model do not fit together. Zero
/// rows never give an error.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::try_predict_values_batch;
/// use libsvm_rs::train::try_svm_train;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter { kernel_type: KernelType::Linear, ..Default::default() };
/// let model = try_svm_train(&problem, &param)?;
/// for (_, decisions) in try_predict_values_batch(&model, &problem.instances)? {
///     assert_eq!(decisions.len(), 1);
/// }
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
pub fn try_predict_values_batch<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    rows: &[R],
) -> Result<Vec<(f64, Vec<f64>)>, SvmError> {
    predict_rows(model, rows, |label, values| Some((label, values.to_vec())))
        .ok_or_else(|| model_error(model))
}

/// Predict many rows in one call with probabilities, or say what is wrong with the model.
///
/// The result has the same bits as the result of [`predict_probability_batch`]. It is `Ok(None)`
/// when the model has no probability support.
///
/// # Errors
///
/// Returns [`SvmError::ModelFormatError`] when the arrays of the model do not fit together. Zero
/// rows never give an error.
///
/// # Example
///
/// ```
/// use libsvm_rs::io::load_problem_from_reader;
/// use libsvm_rs::predict::try_predict_probability_batch;
/// use libsvm_rs::train::try_svm_train;
/// use libsvm_rs::{KernelType, SvmParameter};
/// let problem = load_problem_from_reader(&b"-1 1:-2\n-1 1:-1\n1 1:1\n1 1:2\n"[..])?;
/// let param = SvmParameter {
///     kernel_type: KernelType::Linear,
///     probability: true,
///     ..Default::default()
/// };
/// let model = try_svm_train(&problem, &param)?;
/// let rows = try_predict_probability_batch(&model, &problem.instances)?;
/// assert_eq!(rows.map(|rows| rows.len()), Some(4));
/// Ok::<(), libsvm_rs::SvmError>(())
/// ```
#[expect(
    clippy::type_complexity,
    reason = "The type is the one of `predict_probability_batch` in a `Result`"
)]
pub fn try_predict_probability_batch<R: AsRef<[SvmNode]> + Sync>(
    model: &SvmModel,
    rows: &[R],
) -> Result<Option<Vec<(f64, Vec<f64>)>>, SvmError> {
    probability_method(model)
        .map(|method| probability_rows(model, &method, rows).ok_or_else(|| model_error(model)))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::load_model;
    use crate::io::load_problem;
    use std::path::PathBuf;

    #[test]
    fn predict_vote_tie_takes_the_first_label() {
        let model = SvmModel {
            param: crate::SvmParameter::default(),
            nr_class: 3,
            sv: Vec::new(),
            sv_coef: vec![Vec::new(), Vec::new()],
            rho: vec![-1.0, 1.0, -1.0],
            prob_a: Vec::new(),
            prob_b: Vec::new(),
            prob_density_marks: Vec::new(),
            sv_indices: Vec::new(),
            label: vec![7, -3, 2],
            n_sv: vec![0, 0, 0],
        };
        let mut decisions = [0.0; 3];
        let label = predict_values(&model, &[], &mut decisions);
        // The pairs (0, 1), (0, 2), (1, 2) vote for classes 0, 2, 1.
        // The comparisons are exact (zero tolerance). The model has no support vectors,
        // so each decision value is 0.0 - rho with rho = +-1.0, and a label is an i32
        // converted to f64. Neither step rounds.
        assert_eq!(
            decisions.map(f64::to_bits),
            [1.0_f64, -1.0, 1.0].map(f64::to_bits)
        );
        assert_eq!(
            label.to_bits(),
            7.0_f64.to_bits(),
            "one vote per class must keep the first label"
        );
        assert_eq!(predict(&model, &[]).to_bits(), 7.0_f64.to_bits());
    }

    /// A model without support vectors, so that each decision value is `0.0 - rho`.
    fn model_with_rho(svm_type: SvmType, rho: f64) -> SvmModel {
        SvmModel {
            param: crate::SvmParameter {
                svm_type,
                ..Default::default()
            },
            nr_class: 2,
            sv: Vec::new(),
            sv_coef: vec![Vec::new()],
            rho: vec![rho],
            prob_a: Vec::new(),
            prob_b: Vec::new(),
            prob_density_marks: Vec::new(),
            sv_indices: Vec::new(),
            label: vec![7, -3],
            n_sv: vec![0, 0],
        }
    }

    /// Labels of the call for one row and of a block of four rows, as bits.
    fn labels(model: &SvmModel) -> [Vec<u64>; 2] {
        let block = predict_batch(model, &[[]; 4]);
        [
            vec![predict(model, &[]).to_bits(); 4],
            block.into_iter().map(f64::to_bits).collect(),
        ]
    }

    #[test]
    fn a_decision_value_of_zero_counts_as_negative() {
        // As in C: `sum>0` decides both the vote of a pair and the side of a one-class model.
        for (svm_type, rho, expected) in [
            (SvmType::CSvc, -1.0, 7.0_f64),
            (SvmType::CSvc, 0.0, -3.0),
            (SvmType::CSvc, 1.0, -3.0),
            (SvmType::OneClass, -1.0, 1.0),
            (SvmType::OneClass, 0.0, -1.0),
            (SvmType::OneClass, 1.0, -1.0),
        ] {
            let expected = vec![expected.to_bits(); 4];
            assert_eq!(
                labels(&model_with_rho(svm_type, rho)),
                [expected.clone(), expected],
                "{svm_type:?} with rho {rho}"
            );
        }
    }

    #[test]
    fn class_sizes_must_cover_the_support_vectors() {
        let mut model = model_with_rho(SvmType::CSvc, 0.0);
        model.sv = vec![Vec::new()];
        model.sv_coef = vec![vec![1.0]];
        assert_eq!(checked_predict_values(&model, &[], &mut [0.0]), None);
    }

    /// Label and probabilities of the call for one row and of a block of four rows, as bits.
    fn probability_bits(model: &SvmModel) -> Option<(u64, Vec<u64>)> {
        let bits = |(label, values): (f64, Vec<f64>)| {
            (
                label.to_bits(),
                values.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            )
        };
        let one = predict_probability(model, &[]).map(bits);
        let block = predict_probability_batch(model, &[[]; 4]);
        assert_eq!(block.is_some(), one.is_some());
        for result in block.into_iter().flatten() {
            assert_eq!(Some(bits(result)), one);
        }
        one
    }

    fn expected(label: f64, values: &[f64]) -> (u64, Vec<u64>) {
        (
            label.to_bits(),
            values.iter().map(|v| v.to_bits()).collect(),
        )
    }

    #[test]
    fn probabilities_need_their_arrays() {
        for svm_type in [SvmType::CSvc, SvmType::OneClass, SvmType::EpsilonSvr] {
            assert_eq!(probability_bits(&model_with_rho(svm_type, 0.0)), None);
        }
        let mut model = model_with_rho(SvmType::CSvc, 0.0);
        model.prob_a = vec![0.0];
        assert_eq!(probability_bits(&model), None);
    }

    #[test]
    fn equal_probabilities_give_the_first_label() {
        let mut model = model_with_rho(SvmType::CSvc, 0.0);
        model.prob_a = vec![0.0];
        model.prob_b = vec![0.0];
        assert_eq!(probability_bits(&model), Some(expected(7.0, &[0.5, 0.5])));
    }

    #[test]
    fn pair_probabilities_stay_away_from_zero_and_one() {
        let mut model = model_with_rho(SvmType::CSvc, 0.0);
        model.prob_a = vec![0.0];
        let high = 1.0 - 1e-7;
        model.prob_b = vec![-100.0];
        assert_eq!(
            probability_bits(&model),
            Some(expected(7.0, &[high, 1.0 - high]))
        );
        model.prob_b = vec![100.0];
        assert_eq!(
            probability_bits(&model),
            Some(expected(-3.0, &[1e-7, high]))
        );
    }

    #[test]
    fn a_model_with_one_class_is_certain() {
        let mut model = model_with_rho(SvmType::CSvc, 0.0);
        model.param.probability = true;
        model.nr_class = 1;
        model.label = vec![7];
        model.n_sv = vec![0];
        model.rho.clear();
        model.sv_coef.clear();
        assert_eq!(probability_bits(&model), Some(expected(7.0, &[1.0])));
    }

    #[test]
    fn density_marks_give_the_probability_of_a_one_class_model() {
        let mut model = model_with_rho(SvmType::OneClass, -20.0);
        model.prob_density_marks = (0..10).map(f64::from).collect();
        // A decision value above the last mark gets the highest probability.
        assert_eq!(
            probability_bits(&model),
            Some(expected(1.0, &[0.999, 1.0 - 0.999]))
        );
    }

    #[test]
    fn pair_count_rejects_overflow() {
        assert!(pair_count(0).is_none());
        assert!(pair_count(usize::MAX).is_none());
        assert_eq!(pair_count(3), Some(3));
    }

    #[test]
    fn checked_predict_values_rejects_short_buffer_and_coefficients() {
        let mut model = load_model(&data_dir().join("heart_scale.model")).unwrap();
        assert!(checked_predict_values(&model, &[], &mut []).is_none());
        model.sv_coef.clear();
        assert!(checked_predict_values(&model, &[], &mut [0.0]).is_none());
    }

    #[test]
    fn try_predict_rejects_inconsistent_model() {
        let mut model = load_model(&data_dir().join("heart_scale.model")).unwrap();
        model.rho.clear();
        assert!(checked_predict(&model, &[]).is_none());
    }

    #[test]
    fn try_predict_probability_rejects_short_probability_arrays() {
        let mut model = load_model(&data_dir().join("heart_scale.model")).unwrap();
        model.nr_class = 3;
        model.label.push(3);
        model.n_sv.push(0);
        model.rho.resize(3, 0.0);
        model.sv_coef.push(model.sv_coef.first().unwrap().clone());
        model.prob_a = vec![0.0];
        model.prob_b = vec![0.0];
        assert!(checked_predict_probability(&model, &[]).is_err());
    }

    fn data_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("data")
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
    fn predict_heart_scale() {
        // Load model trained by C LIBSVM and predict on training data
        let model = load_model(&data_dir().join("heart_scale.model")).unwrap();
        let problem = load_problem(&data_dir().join("heart_scale")).unwrap();

        let mut correct = 0;
        for (i, instance) in problem.instances.iter().enumerate() {
            let pred = predict(&model, instance);
            if pred == *problem.labels.get(i).unwrap() {
                correct = i32::checked_add(correct, 1).unwrap();
            }
        }

        let accuracy = f64::from(correct) / problem.labels.len() as f64;
        // C LIBSVM gets ~86.67% accuracy on training set with default params
        assert!(
            accuracy > 0.85,
            "accuracy {:.2}% too low (expected >85%)",
            accuracy * 100.0
        );
    }

    #[test]
    fn predict_values_binary() {
        let model = load_model(&data_dir().join("heart_scale.model")).unwrap();
        let problem = load_problem(&data_dir().join("heart_scale")).unwrap();

        // For binary classification, there's exactly 1 decision value
        let mut dec_values = vec![0.0; 1];
        let label = predict_values(&model, problem.instances.first().unwrap(), &mut dec_values);

        // Decision value should be non-zero
        // Threshold 1e-10: only separates a real decision value from rounding noise near 1e-15.
        assert!(dec_values.first().unwrap().abs() > 1e-10);
        // Label should match what predict returns
        assert_eq!(label, predict(&model, problem.instances.first().unwrap()));
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "Predicted labels are the exact class values 1 and -1"
    )]
    fn predict_probability_binary() {
        let problem = load_problem(&data_dir().join("heart_scale")).unwrap();
        let param = crate::types::SvmParameter {
            svm_type: SvmType::CSvc,
            kernel_type: crate::types::KernelType::Rbf,
            gamma: 1.0 / 13.0,
            c: 1.0,
            cache_size: 100.0,
            eps: 0.001,
            shrinking: true,
            probability: true,
            ..Default::default()
        };

        let model = crate::train::svm_train(&problem, &param);
        assert_ne!(model.prob_a.len(), 0);

        for instance in &problem.instances {
            let result = predict_probability(&model, instance);
            assert!(result.is_some(), "should return probability");
            let (label, probs) = result.unwrap();
            assert!(label == 1.0 || label == -1.0);
            assert_eq!(probs.len(), 2);
            let sum: f64 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "probs sum to {sum}, expected 1.0");
            for &p in &probs {
                assert!((0.0..=1.0).contains(&p), "prob {p} out of [0,1]");
            }
        }
    }

    #[test]
    fn predict_probability_multiclass() {
        let problem = load_problem(&data_dir().join("iris.scale")).unwrap();
        let param = crate::types::SvmParameter {
            svm_type: SvmType::CSvc,
            kernel_type: crate::types::KernelType::Rbf,
            gamma: 0.25,
            c: 1.0,
            cache_size: 100.0,
            eps: 0.001,
            shrinking: true,
            probability: true,
            ..Default::default()
        };

        let model = crate::train::svm_train(&problem, &param);
        assert_eq!(model.nr_class, 3);
        assert_eq!(model.prob_a.len(), 3); // 3 pairs

        for instance in problem.instances.iter().take(10) {
            let result = predict_probability(&model, instance);
            assert!(result.is_some());
            let (_label, probs) = result.unwrap();
            assert_eq!(probs.len(), 3);
            let sum: f64 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "probs sum to {sum}, expected 1.0");
        }
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "Predicted labels are compared with the labels the C tool wrote"
    )]
    fn predict_matches_c_svm_predict() {
        // Run C svm-predict and compare outputs
        // First, let's verify our predictions match by checking a few specific instances
        let model = load_model(&data_dir().join("heart_scale.model")).unwrap();
        let problem = load_problem(&data_dir().join("heart_scale")).unwrap();

        // Run C svm-predict to get reference predictions
        let c_predict = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("vendor")
            .join("libsvm")
            .join("svm-predict");

        if !c_predict.exists() {
            // Skip if C binary not compiled
            return;
        }

        // Write predictions to a temp file
        let output_path = data_dir().join("heart_scale.predict_test");
        let status = std::process::Command::new(&c_predict)
            .args([
                data_dir().join("heart_scale").to_str().unwrap(),
                data_dir().join("heart_scale.model").to_str().unwrap(),
                output_path.to_str().unwrap(),
            ])
            .output();

        if let Ok(output) = status
            && output.status.success()
        {
            let c_preds: Vec<f64> = std::fs::read_to_string(&output_path)
                .unwrap()
                .lines()
                .filter(|l| !l.is_empty())
                .map(|l| l.trim().parse().unwrap())
                .collect();

            assert_eq!(c_preds.len(), problem.labels.len());

            let mut mismatches = 0;
            for (i, instance) in problem.instances.iter().enumerate() {
                let rust_pred = predict(&model, instance);
                if rust_pred != *c_preds.get(i).unwrap() {
                    mismatches = i32::checked_add(mismatches, 1).unwrap();
                }
            }

            assert_eq!(
                mismatches, 0,
                "{mismatches} predictions differ between Rust and C"
            );

            // Clean up
            let _ = std::fs::remove_file(&output_path);
        }
    }
}
