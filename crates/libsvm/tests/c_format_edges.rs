// SPDX-License-Identifier: BSD-3-Clause
//! Edge cases of the text formats where earlier releases differed from C LIBSVM.
#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]

use libsvm_rs::io::{load_model_from_reader, load_problem_from_reader, save_model_to_writer};
use libsvm_rs::predict::{predict, predict_probability, predict_values};
use libsvm_rs::train::svm_train;
use libsvm_rs::{KernelType, SvmNode, SvmParameter, SvmProblem, SvmType, check_parameter};

fn linear(svm_type: SvmType) -> SvmParameter {
    SvmParameter {
        svm_type,
        kernel_type: KernelType::Linear,
        ..SvmParameter::default()
    }
}

fn problem(text: &str) -> SvmProblem {
    load_problem_from_reader(text.as_bytes()).unwrap()
}

#[test]
fn single_class_model_survives_save_and_load() {
    let problem = problem("7 1:1\n7 1:2\n7 1:3\n");
    let model = svm_train(&problem, &linear(SvmType::CSvc));
    let mut text = Vec::new();
    save_model_to_writer(&mut text, &model).unwrap();
    // Written by C svm-train -t 0 for the same rows.
    assert_eq!(
        String::from_utf8(text.clone()).unwrap(),
        "svm_type c_svc\nkernel_type linear\nnr_class 1\ntotal_sv 0\nrho\nlabel 7\nnr_sv 0\nSV\n"
    );
    let loaded = load_model_from_reader(&text[..]).unwrap();
    for row in &problem.instances {
        assert_eq!(predict(&loaded, row).to_bits(), 7.0_f64.to_bits());
        assert_eq!(
            predict_values(&loaded, row, &mut []).to_bits(),
            7.0_f64.to_bits()
        );
    }
}

#[test]
fn single_class_needs_a_classifier_with_one_label() {
    for text in [
        "svm_type epsilon_svr\nkernel_type linear\nnr_class 1\ntotal_sv 0\nrho 0\nSV\n",
        "svm_type c_svc\nkernel_type linear\nnr_class 1\ntotal_sv 0\nrho\nSV\n",
        "svm_type c_svc\nkernel_type linear\nnr_class 0\ntotal_sv 0\nrho\nSV\n",
    ] {
        let error = load_model_from_reader(text.as_bytes()).unwrap_err();
        assert!(
            error.to_string().contains("nr_class must be >= 2"),
            "{error}"
        );
    }
}

#[test]
fn overflowing_numbers_are_rejected_and_named() {
    for (text, message) in [
        (
            "1 1:1e999\n",
            "value is too large for a 64-bit float: 1e999",
        ),
        (
            "1 1:-1e999\n",
            "value is too large for a 64-bit float: -1e999",
        ),
        (
            "1e999 1:1\n",
            "label is too large for a 64-bit float: 1e999",
        ),
    ] {
        let error = load_problem_from_reader(text.as_bytes()).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn training_check_names_the_row_it_cannot_use() {
    for (text, message) in [
        (
            "1 1:1\n0 1:nan\n",
            "feature 1 of row 2 must be finite, got NaN",
        ),
        (
            "1 1:1\n0 1:inf\n",
            "feature 1 of row 2 must be finite, got inf",
        ),
        ("1 1:1\nnan 1:2\n", "label of row 2 must be finite, got NaN"),
        (
            "3e9 1:1\n4e9 1:2\n",
            "class label 3000000000 of row 1 does not fit in an i32",
        ),
    ] {
        let error = check_parameter(&problem(text), &linear(SvmType::CSvc)).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    // One-class training ignores labels, and a regression target may pass the i32 range.
    check_parameter(&problem("nan 1:1\nnan 1:2\n"), &linear(SvmType::OneClass)).unwrap();
    check_parameter(&problem("3e9 1:1\n4e9 1:2\n"), &linear(SvmType::EpsilonSvr)).unwrap();
}

#[test]
fn unused_parameters_may_hold_any_value() {
    let ignored = SvmParameter {
        gamma: f64::NAN,
        coef0: f64::NAN,
        nu: f64::NAN,
        p: f64::NAN,
        ..linear(SvmType::CSvc)
    };
    ignored.validate().unwrap();
    // An infinite C is a hard margin, which C LIBSVM trains.
    let hard_margin = SvmParameter {
        c: f64::INFINITY,
        ..linear(SvmType::CSvc)
    };
    hard_margin.validate().unwrap();
}

#[test]
fn save_reports_a_write_error_of_the_last_block() {
    struct FullDisk;
    impl std::io::Write for FullDisk {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::StorageFull.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let model = svm_train(&problem("1 1:1\n0 1:2\n"), &linear(SvmType::CSvc));
    let buffered = std::io::BufWriter::new(FullDisk);
    assert!(save_model_to_writer(buffered, &model).is_err());
}

#[test]
fn single_class_probability_model_matches_c() {
    let param = SvmParameter {
        probability: true,
        ..linear(SvmType::CSvc)
    };
    let model = svm_train(&problem("7 1:1\n7 1:2\n"), &param);
    let mut text = Vec::new();
    save_model_to_writer(&mut text, &model).unwrap();
    // Written by C svm-train -t 0 -b 1 for the same rows.
    assert_eq!(
        String::from_utf8(text.clone()).unwrap(),
        "svm_type c_svc\nkernel_type linear\nnr_class 1\ntotal_sv 0\nrho\nlabel 7\n\
         probA\nprobB\nnr_sv 0\nSV\n"
    );
    let loaded = load_model_from_reader(&text[..]).unwrap();
    assert!(loaded.has_probability_model());
    assert_eq!(predict_probability(&loaded, &[]), Some((7.0, vec![1.0])));
}

#[test]
fn single_class_probability_needs_both_keywords() {
    for (keywords, expected) in [
        ("probA\nprobB\n", true),
        ("probA\n", false),
        ("probB\n", false),
    ] {
        let text = format!(
            "svm_type c_svc\nkernel_type linear\nnr_class 1\ntotal_sv 0\nrho\nlabel 7\n\
             {keywords}nr_sv 0\nSV\n"
        );
        let model = load_model_from_reader(text.as_bytes()).unwrap();
        assert_eq!(model.has_probability_model(), expected, "{keywords:?}");
    }
}

#[test]
fn one_class_training_accepts_any_number_of_labels() {
    let mut rows = problem("1 1:0 2:1\n");
    rows.instances = (0..20)
        .map(|i| {
            let value = f64::from(i);
            vec![
                SvmNode { index: 1, value },
                SvmNode {
                    index: 2,
                    value: value % 3.0,
                },
            ]
        })
        .collect();
    rows.labels = vec![1.0; 20];
    let param = SvmParameter {
        svm_type: SvmType::OneClass,
        gamma: 0.1,
        probability: true,
        ..SvmParameter::default()
    };
    let expected = svm_train(&rows, &param);
    assert!(expected.has_probability_model());
    for labels in [vec![], vec![1.0; 3], vec![1.0; 30]] {
        rows.labels = labels;
        check_parameter(&rows, &param).unwrap();
        assert_eq!(svm_train(&rows, &param), expected);
    }

    rows.labels.clear();
    rows.instances.push(vec![SvmNode {
        index: 1,
        value: f64::NAN,
    }]);
    let error = check_parameter(&rows, &param).unwrap_err().to_string();
    assert!(error.contains("feature 1 of row 21"), "{error}");
    rows.instances.clear();
    let error = check_parameter(&rows, &param).unwrap_err().to_string();
    assert!(error.contains("no instances"), "{error}");
}

#[test]
fn three_class_model_survives_save_and_load() {
    let problem = problem("1 1:1\n1 1:2\n2 1:4\n2 1:5\n3 1:8\n3 1:9\n");
    let model = svm_train(&problem, &linear(SvmType::CSvc));
    assert_eq!(model.sv_coef.len(), 2);
    let mut text = Vec::new();
    save_model_to_writer(&mut text, &model).unwrap();
    let loaded = load_model_from_reader(&text[..]).unwrap();
    // Zero tolerance: 17 digits restore every value exactly, and a label is a whole number.
    assert_eq!(loaded.sv_coef, model.sv_coef);
    for (row, label) in problem.instances.iter().zip(&problem.labels) {
        assert_eq!(predict(&loaded, row).to_bits(), label.to_bits());
    }
}

#[test]
fn class_weights_matter_for_c_svc_only() {
    let weight = vec![(1, f64::NAN)];
    let with = |svm_type| SvmParameter {
        weight: weight.clone(),
        ..linear(svm_type)
    };
    let error = with(SvmType::CSvc).validate().unwrap_err().to_string();
    assert!(error.contains("weight of class 1"), "{error}");
    with(SvmType::NuSvc).validate().unwrap();
}

#[test]
fn classifier_probability_needs_both_sigmoid_values() {
    let mut model = svm_train(&problem("1 1:1\n-1 1:-1\n"), &linear(SvmType::CSvc));
    for (prob_a, prob_b, expected) in [
        (vec![], vec![], false),
        (vec![1.0], vec![], false),
        (vec![], vec![1.0], false),
        (vec![1.0], vec![1.0], true),
    ] {
        model.prob_a = prob_a;
        model.prob_b = prob_b;
        assert_eq!(model.has_probability_model(), expected);
    }
}
