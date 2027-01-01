// SPDX-License-Identifier: BSD-3-Clause
//! Limits at the edges of model files, options, and parameter validation.

#![expect(
    clippy::unwrap_used,
    reason = "Tests unwrap known-valid models and results"
)]

use libsvm_rs::cross_validation::svm_cross_validation;
use libsvm_rs::io::{
    LoadOptions, load_model_from_reader_with_options, load_problem_from_reader_with_options,
};
use libsvm_rs::{KernelType, SvmNode, SvmParameter, SvmProblem, SvmType, check_parameter};

fn load_model_text(text: &str) -> libsvm_rs::SvmModel {
    load_model_from_reader_with_options(text.as_bytes(), &LoadOptions::default()).unwrap()
}

#[test]
fn model_with_polynomial_kernel_and_degree_loads() {
    let text = "svm_type epsilon_svr\nkernel_type polynomial\ndegree 2\ngamma 0.5\ncoef0 1\nnr_class 2\ntotal_sv 1\nrho 0\nSV\n1 1:2\n";
    let model = load_model_text(text);
    assert_eq!(model.param.kernel_type, KernelType::Polynomial);
    assert_eq!(model.param.degree, 2);
}

#[test]
fn model_with_zero_degree_loads() {
    let text = "svm_type epsilon_svr\nkernel_type linear\ndegree 0\nnr_class 2\ntotal_sv 1\nrho 0\nSV\n1 1:2\n";
    let model = load_model_text(text);
    assert_eq!(model.param.degree, 0);

    let negative = "svm_type epsilon_svr\nkernel_type linear\ndegree -1\nnr_class 2\ntotal_sv 1\nrho 0\nSV\n1 1:2\n";
    let error = load_model_from_reader_with_options(negative.as_bytes(), &LoadOptions::default())
        .unwrap_err();
    assert!(error.to_string().contains("degree must be >= 0"), "{error}");
}

#[test]
fn model_with_zero_gamma_loads() {
    let text = "svm_type epsilon_svr\nkernel_type rbf\ngamma 0\nnr_class 2\ntotal_sv 1\nrho 0\nSV\n1 1:2\n";
    let model = load_model_text(text);
    assert_eq!(model.param.gamma.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn model_nr_class_equal_to_cap_loads() {
    let text =
        "svm_type epsilon_svr\nkernel_type linear\nnr_class 2\ntotal_sv 1\nrho 0\nSV\n1 1:2\n";
    let options = LoadOptions {
        max_nr_class: 2,
        ..LoadOptions::default()
    };
    let model = load_model_from_reader_with_options(text.as_bytes(), &options).unwrap();
    assert_eq!(model.nr_class, 2);
}

#[test]
fn problem_at_exact_max_bytes_loads() {
    let text = "1 1:1\n";
    let max_bytes = u64::try_from(text.len()).unwrap();
    let options = LoadOptions {
        max_bytes,
        ..LoadOptions::default()
    };
    let problem = load_problem_from_reader_with_options(text.as_bytes(), &options).unwrap();
    assert_eq!(problem.labels.len(), 1);

    let smaller = LoadOptions {
        max_bytes: max_bytes.saturating_sub(1),
        ..LoadOptions::default()
    };
    assert!(load_problem_from_reader_with_options(text.as_bytes(), &smaller).is_err());
}

#[test]
fn problem_keeps_final_line_without_newline() {
    for text in ["1 1:1", "1 1:1\n"] {
        let problem =
            load_problem_from_reader_with_options(text.as_bytes(), &LoadOptions::default())
                .unwrap();
        assert_eq!(problem.labels, vec![1.0]);
        assert_eq!(problem.instances.len(), 1);
    }
}

#[test]
fn parameter_validation_accepts_zero_degree_for_polynomial() {
    let param = SvmParameter {
        kernel_type: KernelType::Polynomial,
        degree: 0,
        ..SvmParameter::default()
    };
    param.validate().unwrap();

    let negative = SvmParameter {
        degree: -1,
        ..param
    };
    assert!(negative.validate().is_err());
}

#[test]
fn parameter_validation_accepts_nu_equal_to_one() {
    for svm_type in [SvmType::NuSvc, SvmType::OneClass, SvmType::NuSvr] {
        let param = SvmParameter {
            svm_type,
            nu: 1.0,
            ..SvmParameter::default()
        };
        param.validate().unwrap();
    }

    let above = SvmParameter {
        svm_type: SvmType::NuSvc,
        nu: 1.0_f64.next_up(),
        ..SvmParameter::default()
    };
    assert!(above.validate().is_err());
}

#[test]
fn check_parameter_accepts_nu_at_feasibility_boundary() {
    let problem = SvmProblem {
        labels: vec![1.0, 1.0, -1.0, -1.0],
        instances: (0u32..4)
            .map(|value| {
                vec![SvmNode {
                    index: 1,
                    value: f64::from(value),
                }]
            })
            .collect(),
    };
    let param = SvmParameter {
        svm_type: SvmType::NuSvc,
        kernel_type: KernelType::Linear,
        nu: 1.0,
        ..SvmParameter::default()
    };
    check_parameter(&problem, &param).unwrap();
}

#[test]
fn probability_cross_validation_keeps_fold_order() {
    let labels: Vec<f64> = (0..80)
        .map(|i| if (i * 17) % 3 == 0 { 1.0 } else { -1.0 })
        .collect();
    let instances: Vec<Vec<SvmNode>> = (0..80)
        .map(|i| {
            vec![
                SvmNode {
                    index: 1,
                    value: f64::from((i * 37) % 41) / 20.0 - 1.0,
                },
                SvmNode {
                    index: 2,
                    value: f64::from((i * 53) % 43) / 21.0 - 1.0,
                },
            ]
        })
        .collect();
    let problem = SvmProblem { labels, instances };
    let param = SvmParameter {
        svm_type: SvmType::CSvc,
        kernel_type: KernelType::Rbf,
        gamma: 0.5,
        c: 1.0,
        probability: true,
        ..SvmParameter::default()
    };
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    for _ in 0..20 {
        for value in svm_cross_validation(&problem, &param, 2) {
            for byte in value.to_bits().to_le_bytes() {
                digest ^= u64::from(byte);
                digest = digest.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    // The number records this crate's own predictions. It shows a change in the
    // folds or their order; it is not a comparison with the C program.
    #[cfg(target_os = "linux")]
    assert_eq!(digest, 8_916_754_030_295_429_669);
    #[cfg(not(target_os = "linux"))]
    let _ = digest;
}
