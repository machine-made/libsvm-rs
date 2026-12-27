// SPDX-License-Identifier: BSD-3-Clause
//! The message handler receives the progress text of C LIBSVM, and the library prints nothing.

#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]

use libsvm_rs::cross_validation::svm_cross_validation;
use libsvm_rs::io::load_problem_from_reader;
use libsvm_rs::predict::predict_probability;
use libsvm_rs::train::svm_train;
use libsvm_rs::{
    KernelType, Message, SvmParameterBuilder, SvmType, set_message_handler, set_quiet,
};
use std::sync::{Mutex, PoisonError};

/// The handler belongs to the whole process, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

static RECEIVED: Mutex<Vec<(bool, String)>> = Mutex::new(Vec::new());

fn record(message: Message<'_>) {
    let entry = match message {
        Message::Progress(text) => (false, text.to_owned()),
        Message::Warning(text) => (true, text.to_owned()),
    };
    RECEIVED.lock().unwrap().push(entry);
}

fn take(warnings: bool) -> String {
    let mut received = RECEIVED.lock().unwrap();
    let text = received
        .iter()
        .filter(|(is_warning, _)| *is_warning == warnings)
        .map(|(_, text)| text.as_str())
        .collect();
    received.clear();
    text
}

#[test]
fn handler_gets_the_c_text_until_it_is_silenced_or_removed() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let problem = load_problem_from_reader(&b"1 1:1\n-1 1:-1\n"[..]).unwrap();
    let param = SvmParameterBuilder::new()
        .kernel_type(KernelType::Linear)
        .c(1.0)
        .build()
        .unwrap();

    set_message_handler(Some(record));
    let _ = svm_train(&problem, &param);
    // C svm-train prints exactly this text for this problem.
    assert_eq!(
        take(false),
        "*\noptimization finished, #iter = 1\nnu = 0.500000\n\
         obj = -0.500000, rho = 0.000000\nnSV = 2, nBSV = 0\nTotal nSV = 2\n"
    );

    let mut weighted = param.clone();
    weighted.weight = vec![(7, 2.0)];
    let _ = svm_train(&problem, &weighted);
    assert_eq!(
        take(true),
        "WARNING: class label 7 specified in weight is not found\n"
    );

    set_quiet(true);
    let _ = svm_train(&problem, &weighted);
    assert_eq!(take(true), "");
    set_quiet(false);

    set_message_handler(None);
    let _ = svm_train(&problem, &weighted);
    assert_eq!(take(false), "");
}

/// Shrinking makes the solver rebuild its gradient. It then advises `-h 0` when fewer than
/// half of the active rows are free: 3 of 7 in the second problem, and 3 of 6 in the first.
/// The expected text comes from C `svm-train -s 3 -t 0`.
#[test]
fn shrinking_advice_and_regression_nu_match_c() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let half_free: &[u8] = b"\
         -0.2 1:1.0 2:1.0\n\
         -1.7 1:-1.5 2:-4.5\n\
         -0.9 1:-0.5 2:2.5\n\
         -0.7 1:-3.0 2:-2.0\n\
         1.7 1:3.0 2:3.5\n\
         3.6 1:4.0 2:1.5\n\
         -0.9 1:-3.5 2:4.5\n\
         1.7 1:3.5 2:1.5\n\
         2.5 1:1.5 2:2.0\n\
         0.9 1:1.5 2:-1.5\n\
         2.1 1:4.5 2:2.5\n\
         2.9 1:4.5 2:0.5\n\
";
    let fewer_free: &[u8] = b"\
         -2.2 1:-2.0 2:2.5\n\
         -0.6 1:0.5 2:-3.5\n\
         0.7 1:2.0 2:-3.5\n\
         0.0 1:0.0 2:-2.0\n\
         1.5 1:1.0 2:0.5\n\
         -4.1 1:-3.5 2:-1.0\n\
         -0.4 1:-1.5 2:1.5\n\
         -1.1 1:-1.5 2:1.0\n\
         -6.5 1:-4.5 2:1.5\n\
         5.4 1:4.5 2:-3.5\n\
         1.5 1:2.5 2:-1.5\n\
         2.7 1:2.5 2:3.5\n\
";
    let param = SvmParameterBuilder::new()
        .svm_type(SvmType::EpsilonSvr)
        .kernel_type(KernelType::Linear)
        .build()
        .unwrap();
    set_message_handler(Some(record));
    for (text, expected) in [
        (
            half_free,
            "..*\noptimization finished, #iter = 61\nnu = 0.794488\n\
             obj = -6.786776, rho = -0.244354\nnSV = 11, nBSV = 8\n",
        ),
        (
            fewer_free,
            "..\nWARNING: using -h 0 may be faster\n*\noptimization finished, #iter = 71\n\
             nu = 0.896429\nobj = -7.549277, rho = 0.355367\nnSV = 12, nBSV = 9\n",
        ),
    ] {
        let _ = svm_train(&load_problem_from_reader(text).unwrap(), &param);
        assert_eq!(take(false), expected);
    }
    set_message_handler(None);
}

/// Both fits converge here, so C reports no iteration limit.
#[test]
fn converged_probability_fits_report_no_limit() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let text: &[u8] = b"\
         1 1:1.0 2:2.0\n\
         2 1:3.0 2:0.5\n\
         3 1:6.5 2:1.5\n\
         1 1:3.0 2:-1.5\n\
         2 1:4.5 2:-2.0\n\
         3 1:7.5 2:1.5\n\
         1 1:1.5 2:2.0\n\
         2 1:3.0 2:-0.5\n\
         3 1:7.0 2:1.5\n\
         1 1:2.5 2:2.0\n\
         2 1:4.0 2:1.0\n\
         3 1:7.0 2:-1.0\n\
         1 1:1.0 2:-1.0\n\
         2 1:5.5 2:2.0\n\
         3 1:6.0 2:-2.0\n\
         1 1:3.0 2:-1.5\n\
         2 1:3.0 2:-2.0\n\
         3 1:5.5 2:-2.0\n\
         1 1:3.5 2:0.0\n\
         2 1:4.0 2:1.0\n\
         3 1:7.0 2:1.0\n\
         1 1:2.0 2:1.5\n\
         2 1:3.0 2:0.5\n\
         3 1:4.5 2:-2.0\n\
";
    let problem = load_problem_from_reader(text).unwrap();
    let param = SvmParameterBuilder::new()
        .kernel_type(KernelType::Linear)
        .probability(true)
        .build()
        .unwrap();
    set_message_handler(Some(record));
    let model = svm_train(&problem, &param);
    let progress = take(false);
    assert!(progress.contains("Total nSV"));
    assert!(!progress.contains("two-class probability"), "{progress}");
    for row in &problem.instances {
        assert!(predict_probability(&model, row).is_some());
    }
    assert_eq!(take(false), "");
    set_message_handler(None);
}

#[test]
fn only_more_folds_than_rows_give_a_warning() {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let problem = load_problem_from_reader(&b"1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n"[..]).unwrap();
    let param = SvmParameterBuilder::new().build().unwrap();
    set_message_handler(Some(record));
    for (folds, expected) in [
        (4, ""),
        (
            5,
            "WARNING: # folds (5) > # data (4). Will use # folds = # data instead \
             (i.e., leave-one-out cross validation)\n",
        ),
    ] {
        let _ = svm_cross_validation(&problem, &param, folds);
        assert_eq!(take(true), expected);
    }
    set_message_handler(None);
}
