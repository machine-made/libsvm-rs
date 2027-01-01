// SPDX-License-Identifier: BSD-3-Clause
//! The calls that return an error give the bits of the calls that panic, and name each fault.

use libsvm_rs::cross_validation::{svm_cross_validation, try_svm_cross_validation};
use libsvm_rs::io::{load_model_from_reader, load_problem, save_model_to_writer};
use libsvm_rs::predict::{
    predict, predict_batch, predict_probability, predict_probability_batch, predict_values,
    predict_values_batch, try_predict, try_predict_batch, try_predict_probability,
    try_predict_probability_batch, try_predict_values, try_predict_values_batch,
};
use libsvm_rs::train::{svm_train, try_svm_train};
use libsvm_rs::{KernelType, SvmError, SvmModel, SvmNode, SvmParameter, SvmProblem, SvmType};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;

type TestResult = Result<(), Box<dyn Error>>;

const TYPES: [SvmType; 5] = [
    SvmType::CSvc,
    SvmType::NuSvc,
    SvmType::OneClass,
    SvmType::EpsilonSvr,
    SvmType::NuSvr,
];

fn row(nodes: &[(i32, f64)]) -> Vec<SvmNode> {
    nodes
        .iter()
        .map(|&(index, value)| SvmNode { index, value })
        .collect()
}

/// Three classes with four rows each.
fn three_classes() -> SvmProblem {
    let rows = [
        (1.0, -2.0, 0.5),
        (1.0, -1.5, 0.25),
        (1.0, -1.0, 0.75),
        (1.0, -0.5, 0.0),
        (2.0, 0.5, -1.0),
        (2.0, 1.0, -0.5),
        (2.0, 1.5, -0.75),
        (2.0, 2.0, -0.25),
        (3.0, 0.25, 2.0),
        (3.0, -0.25, 2.5),
        (3.0, 0.75, 3.0),
        (3.0, 0.0, 2.25),
    ];
    SvmProblem {
        labels: rows.iter().map(|row| row.0).collect(),
        instances: rows
            .iter()
            .map(|&(_, x, y)| row(&[(1, x), (2, y)]))
            .collect(),
    }
}

fn param(svm_type: SvmType) -> SvmParameter {
    SvmParameter {
        svm_type,
        gamma: 0.5,
        ..SvmParameter::default()
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn pair_bits((label, values): &(f64, Vec<f64>)) -> (u64, Vec<u64>) {
    (label.to_bits(), bits(values))
}

fn model_text(model: &SvmModel) -> Result<Vec<u8>, SvmError> {
    let mut text = Vec::new();
    save_model_to_writer(&mut text, model)?;
    Ok(text)
}

/// The text of an error, or a note that there was none.
fn message<T>(result: Result<T, SvmError>) -> String {
    result
        .err()
        .map_or_else(|| "no error".into(), |error| error.to_string())
}

#[test]
fn training_and_prediction_have_the_bits_of_the_calls_that_panic() -> TestResult {
    let problem = three_classes();
    for svm_type in TYPES {
        let param = param(svm_type);
        let model = try_svm_train(&problem, &param)?;
        let text = model_text(&model)?;
        assert_eq!(
            text,
            model_text(&svm_train(&problem, &param))?,
            "{svm_type:?}"
        );
        load_model_from_reader(&text[..])?;

        let rows = &problem.instances;
        assert_eq!(
            bits(&try_predict_batch(&model, rows)?),
            bits(&predict_batch(&model, rows))
        );
        let batch: Vec<_> = try_predict_values_batch(&model, rows)?
            .iter()
            .map(pair_bits)
            .collect();
        let expected: Vec<_> = predict_values_batch(&model, rows)
            .iter()
            .map(pair_bits)
            .collect();
        assert_eq!(batch, expected);
        for row in rows {
            assert_eq!(
                try_predict(&model, row)?.to_bits(),
                predict(&model, row).to_bits()
            );
            let (mut ours, mut expected) = ([0.0; 3], [0.0; 3]);
            let label = try_predict_values(&model, row, &mut ours)?;
            assert_eq!(
                label.to_bits(),
                predict_values(&model, row, &mut expected).to_bits()
            );
            assert_eq!(bits(&ours), bits(&expected));
            assert!(try_predict_probability(&model, row)?.is_none());
        }
        assert!(try_predict_probability_batch(&model, rows)?.is_none());
    }
    Ok(())
}

#[test]
fn a_parameter_that_the_kernel_ignores_may_hold_any_value() -> TestResult {
    let problem = three_classes();
    let linear = SvmParameter {
        kernel_type: KernelType::Linear,
        degree: -1,
        gamma: f64::NAN,
        coef0: f64::INFINITY,
        ..param(SvmType::CSvc)
    };
    let rbf = SvmParameter {
        kernel_type: KernelType::Rbf,
        gamma: 0.5,
        ..linear.clone()
    };
    for param in [linear, rbf] {
        let mut model = try_svm_train(&problem, &param)?;
        assert_eq!(model.param.degree, -1);
        assert_eq!(model.param.gamma.to_bits(), param.gamma.to_bits());
        assert_eq!(model.param.coef0.to_bits(), param.coef0.to_bits());
        let text = model_text(&model)?;
        assert_eq!(text, model_text(&svm_train(&problem, &param))?);
        load_model_from_reader(&text[..])?;
        // The message names the real fault.
        model.rho.clear();
        assert_eq!(
            message(try_predict_batch(&model, &problem.instances)),
            "model format error: rho has 0 entries, expected 3 for svm_type c_svc"
        );
    }
    Ok(())
}

/// The results of every call that draws random numbers, as text.
fn random_results(use_try: bool) -> Result<String, Box<dyn Error>> {
    let problem = three_classes();
    let mut results = Vec::new();
    for svm_type in TYPES {
        let param = SvmParameter {
            probability: true,
            ..param(svm_type)
        };
        let (targets, model) = if use_try {
            // A rejected input must not move the random stream.
            let mut wrong = three_classes();
            wrong.instances.push(Vec::new());
            assert!(try_svm_cross_validation(&wrong, &param, 3).is_err());
            wrong.instances.truncate(1);
            wrong.instances.push(row(&[(2, 1.0), (1, 1.0)]));
            assert!(try_svm_train(&wrong, &param).is_err());
            if matches!(svm_type, SvmType::CSvc | SvmType::NuSvc) {
                assert!(try_svm_cross_validation(&problem, &param, 1).is_err());
                // One row of each class: the last of two folds holds every row.
                let single = SvmProblem {
                    labels: vec![1.0, 2.0, 3.0],
                    instances: problem.instances.iter().take(3).cloned().collect(),
                };
                let param = SvmParameter {
                    nu: 0.1,
                    ..param.clone()
                };
                assert!(
                    message(try_svm_cross_validation(&single, &param, 2))
                        .contains("fold 2 of 2 has no training rows")
                );
            }
            (
                try_svm_cross_validation(&problem, &param, 3)?,
                try_svm_train(&problem, &param)?,
            )
        } else {
            (
                svm_cross_validation(&problem, &param, 3),
                svm_train(&problem, &param),
            )
        };
        let rows = &problem.instances;
        let (batch, single) = if use_try {
            (
                try_predict_probability_batch(&model, rows)?,
                rows.iter()
                    .map(|row| try_predict_probability(&model, row))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            (
                predict_probability_batch(&model, rows),
                rows.iter()
                    .map(|row| predict_probability(&model, row))
                    .collect(),
            )
        };
        if matches!(svm_type, SvmType::CSvc | SvmType::NuSvc) {
            assert!(batch.is_some(), "{svm_type:?} lost its probabilities");
        }
        results.push(format!(
            "{:?} {:?} {:?} {}",
            bits(&targets),
            batch.map(|rows| rows.iter().map(pair_bits).collect::<Vec<_>>()),
            single
                .iter()
                .map(|row| row.as_ref().map(pair_bits))
                .collect::<Vec<_>>(),
            String::from_utf8(model_text(&model)?)?
        ));
    }
    Ok(results.join("\n"))
}

/// Each process starts its own random stream, so two processes can compare the same place in it.
#[test]
fn random_calls_have_the_bits_of_the_calls_that_panic() -> TestResult {
    const CALLS: &str = "LIBSVM_RS_TEST_CALLS";
    const OUTPUT: &str = "LIBSVM_RS_TEST_OUTPUT";
    if let (Some(calls), Some(output)) = (std::env::var_os(CALLS), std::env::var_os(OUTPUT)) {
        std::fs::write(output, random_results(calls == "try")?)?;
        return Ok(());
    }

    let mut results = Vec::new();
    for calls in ["try", "panic"] {
        let output: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("try-calls-{}-{calls}", std::process::id()));
        let status = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "random_calls_have_the_bits_of_the_calls_that_panic",
            ])
            .env(CALLS, calls)
            .env(OUTPUT, &output)
            .status()?;
        assert!(status.success(), "{calls}: {status}");
        results.push(std::fs::read_to_string(&output)?);
        std::fs::remove_file(&output)?;
    }
    let [ours, expected] = results.as_slice() else {
        return Err("two results are needed".into());
    };
    assert!(ours.contains("probA"), "{ours}");
    assert_eq!(ours, expected);
    Ok(())
}

#[test]
fn a_real_data_set_passes_the_row_checks() -> TestResult {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let problem = load_problem(&data.join("heart_scale"))?;
    let param = SvmParameter::default();
    let model = try_svm_train(&problem, &param)?;
    assert_eq!(
        model_text(&model)?,
        model_text(&svm_train(&problem, &param))?
    );
    Ok(())
}

#[test]
fn training_and_cross_validation_name_the_fault_of_the_input() {
    let good = three_classes();
    let with_row = |nodes: &[(i32, f64)]| {
        let mut problem = good.clone();
        if let Some(second) = problem.instances.get_mut(1) {
            *second = row(nodes);
        }
        problem
    };
    let mut fewer_labels = good.clone();
    fewer_labels.labels.pop();
    let empty = SvmProblem {
        labels: Vec::new(),
        instances: Vec::new(),
    };
    for (problem, expected) in [
        (
            fewer_labels,
            "labels length (11) does not match instance length (12)",
        ),
        (empty, "problem has no instances"),
        (
            with_row(&[(1, f64::NAN)]),
            "feature 1 of row 2 must be finite, got NaN",
        ),
        (
            with_row(&[(-1, 1.0), (2, 1.0)]),
            "feature index -1 of row 2 is negative; use 0 or more",
        ),
        (
            with_row(&[(1, 1.0), (3, 1.0), (2, 1.0)]),
            "feature indices of row 2 must be ascending: 2 follows 3",
        ),
        (
            with_row(&[(2, 1.0), (2, 1.0)]),
            "feature indices of row 2 must be ascending: 2 follows 2",
        ),
    ] {
        let expected = format!("invalid parameter: {expected}");
        let param = param(SvmType::CSvc);
        assert_eq!(message(try_svm_train(&problem, &param)), expected);
        assert_eq!(
            message(try_svm_cross_validation(&problem, &param, 2)),
            expected
        );
    }
    let no_cost = SvmParameter {
        c: 0.0,
        ..SvmParameter::default()
    };
    assert_eq!(
        message(try_svm_train(&good, &no_cost)),
        "invalid parameter: C <= 0"
    );
}

#[test]
fn cross_validation_names_an_empty_fold_and_missing_labels() -> TestResult {
    let mut problem = three_classes();
    assert_eq!(
        message(try_svm_cross_validation(&problem, &param(SvmType::CSvc), 1)),
        "invalid parameter: fold 1 of 1 has no training rows; use more folds, up to one per row, or add more rows"
    );
    // One-class training ignores the labels, and cross-validation needs one per row.
    problem.labels.clear();
    try_svm_train(&problem, &param(SvmType::OneClass))?;
    assert_eq!(
        message(try_svm_cross_validation(
            &problem,
            &param(SvmType::OneClass),
            2
        )),
        "invalid parameter: labels length (0) does not match instance length (12)"
    );
    Ok(())
}

#[test]
fn a_margin_of_zero_is_an_error() {
    let problem = SvmProblem {
        labels: vec![1.0, -1.0],
        instances: vec![row(&[(1, 1.0)]), row(&[(1, 1.0)])],
    };
    let param = SvmParameter {
        kernel_type: KernelType::Linear,
        ..param(SvmType::NuSvc)
    };
    assert_eq!(
        message(try_svm_train(&problem, &param)),
        "model format error: nu-SVC found a margin of zero, so rho is NaN and the model has no meaning; use C-SVC for this data"
    );
}

#[test]
fn a_precomputed_kernel_needs_the_column_of_each_sample() -> TestResult {
    let param = SvmParameter {
        kernel_type: KernelType::Precomputed,
        ..param(SvmType::CSvc)
    };
    let complete = SvmProblem {
        labels: vec![1.0, -1.0],
        instances: vec![
            row(&[(0, 1.0), (1, 4.0), (2, -2.0)]),
            row(&[(0, 2.0), (1, -2.0), (2, 1.0)]),
        ],
    };
    try_svm_train(&complete, &param)?;

    // Both rows name the first sample, so the second column is not needed.
    let mut repeated = complete.clone();
    repeated.instances = vec![row(&[(0, 1.0), (1, 4.0)]), row(&[(0, 1.0), (1, 4.0)])];
    try_svm_train(&repeated, &param)?;

    for (second, column) in [
        (row(&[(0, 2.0), (1, -2.0)]), 2),
        (row(&[(0, 2.0), (2, 1.0)]), 1),
        (row(&[(0, 2.0), (2, 1.0), (3, 1.0)]), 1),
        (row(&[(0, 2.0)]), 1),
    ] {
        let mut problem = complete.clone();
        problem.instances.pop();
        problem.instances.push(second);
        assert_eq!(
            message(try_svm_train(&problem, &param)),
            format!(
                "invalid parameter: precomputed kernel row 2 has no value for sample {column}; write each column from 1 to 2, also a zero"
            )
        );
    }
    Ok(())
}

#[test]
fn prediction_names_the_fault_of_the_model() -> TestResult {
    let problem = three_classes();
    let rows = &problem.instances;
    let first = rows.first().ok_or("no row")?;
    let trained = try_svm_train(
        &problem,
        &SvmParameter {
            probability: true,
            ..param(SvmType::CSvc)
        },
    )?;
    assert_eq!(
        message(try_predict_values(&trained, first, &mut [0.0; 2])),
        "invalid parameter: dec_values has length 2, but this model needs 3, one per class pair"
    );

    let mut no_rho = trained.clone();
    no_rho.rho.clear();
    let mut no_coefficients = trained.clone();
    no_coefficients.sv_coef.pop();
    let mut no_labels = trained.clone();
    no_labels.label.clear();
    // This class count asks for more memory than any computer has. With 32 bits, the number of
    // class pairs is too large for `usize`.
    let mut huge = trained.clone();
    huge.nr_class = 1 << 31;
    for (model, expected) in [
        (&no_rho, "rho has 0 entries, expected 3 for svm_type c_svc"),
        (&no_coefficients, "sv_coef has 1 rows, expected 2"),
        (
            &no_labels,
            "label has 0 entries, expected nr_class (3) for svm_type c_svc",
        ),
        (
            &huge,
            if cfg!(target_pointer_width = "64") {
                "rho has 3 entries, expected 2305843008139952128 for svm_type c_svc"
            } else {
                "class pair count overflow; set nr_class to a smaller value"
            },
        ),
    ] {
        let expected = format!("model format error: {expected}");
        assert_eq!(message(try_predict(model, first)), expected);
        assert_eq!(
            message(try_predict_values(model, first, &mut [0.0; 3])),
            expected
        );
        assert_eq!(message(try_predict_probability(model, first)), expected);
        assert_eq!(message(try_predict_batch(model, rows)), expected);
        assert_eq!(message(try_predict_values_batch(model, rows)), expected);
        assert_eq!(
            message(try_predict_probability_batch(model, rows)),
            expected
        );
        // Zero rows need nothing from the model.
        let none: [Vec<SvmNode>; 0] = [];
        assert_eq!(try_predict_batch(model, &none)?, [0.0; 0]);
    }

    let mut one_sigmoid = trained;
    one_sigmoid.prob_a.truncate(1);
    assert_eq!(
        message(try_predict_probability(&one_sigmoid, first)),
        "model format error: probA has 1 entries, expected 3"
    );
    // The label alone does not read the sigmoids.
    try_predict(&one_sigmoid, first)?;
    Ok(())
}
