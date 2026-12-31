// SPDX-License-Identifier: BSD-3-Clause
//! Inputs that lead the sigmoid fit of two-class probabilities through its rare paths.
//!
//! All expected values come from the functions of the same names in `vendor/libsvm/svm.cpp`. The
//! fit uses `exp`, and the folds use `rand`, so the digits hold for glibc on `x86_64`.

#![cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
#![expect(clippy::unwrap_used, reason = "A test fails if its lock is broken")]

use libsvm_rs::probability::{sigmoid_train, svm_binary_svc_probability};
use libsvm_rs::{KernelType, Message, SvmNode, SvmParameter, SvmProblem, set_message_handler};
use std::sync::Mutex;

/// The progress messages of this process.
static MESSAGES: Mutex<String> = Mutex::new(String::new());

fn record(message: Message<'_>) {
    if let Message::Progress(text) = message {
        MESSAGES.lock().unwrap().push_str(text);
    }
}

fn assert_fit(result: (f64, f64), expected: (f64, f64)) {
    assert_eq!(result.0.to_bits(), expected.0.to_bits(), "{result:?}");
    assert_eq!(result.1.to_bits(), expected.1.to_bits(), "{result:?}");
}

/// One positive row against 25 negative rows makes the first full step too long, so the start
/// value of the objective and the limit for a sufficient decrease decide the result.
#[test]
fn shortened_first_step_matches_c() {
    let values = [
        -475.0, 47.5, -1.25, 4.5, 2.5, 22.5, 0.0, 5.0, 32.5, -45.0, 150.0, -0.25, -150.0, 17.5,
        0.5, 4.75, -425.0, -2.25, 0.0, -0.75, 3.75, -1.0, -25.0, 0.0, 0.75, 0.75,
    ];
    let mut labels = [-1.0; 26];
    labels[0] = 1.0;
    let expected = (0.005_956_989_594_120_689_5, 3.283_833_577_086_852);
    assert_fit(sigmoid_train(&values, &labels), expected);

    // C counts every label that is not above zero as negative.
    let zero_labels = labels.map(|label| if label > 0.0 { 1.0 } else { 0.0 });
    assert_fit(sigmoid_train(&values, &zero_labels), expected);
}

/// One test, because both parts share the message handler or the random numbers of the process.
#[test]
fn failed_line_search_and_unusual_labels_match_c() {
    set_message_handler(Some(record));
    let values = [3.0, 2.0, 20.0, 3.75, -150.0, 425.0, -0.5, -325.0];
    let labels = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0];
    assert_fit(
        sigmoid_train(&values, &labels),
        (0.002_670_545_011_078_216_8, -0.464_452_434_742_854_2),
    );
    assert_eq!(
        *MESSAGES.lock().unwrap(),
        "Line search fails in two-class probability estimates\n"
    );

    // Class 0 counts as negative, and the label of the first class scales the decision values.
    let param = SvmParameter {
        kernel_type: KernelType::Linear,
        ..SvmParameter::default()
    };
    for (high, low, expected) in [
        (1.0, 0.0, (0.0, 0.314_742_092_084_487_8)),
        (
            2.0,
            -1.0,
            (-0.347_019_212_354_347_2, 0.118_111_575_113_094_63),
        ),
    ] {
        let rows = (0_u32..12).map(|row| (row, f64::from(row * 7 % 12)));
        let problem = SvmProblem {
            // Row 3 has the wrong class.
            labels: rows
                .clone()
                .map(|(row, value)| {
                    if (value > 5.0) == (row == 3) {
                        low
                    } else {
                        high
                    }
                })
                .collect(),
            instances: rows
                .map(|(_, value)| vec![SvmNode { index: 1, value }])
                .collect(),
        };
        assert_fit(
            svm_binary_svc_probability(&problem, &param, 1.0, 1.0),
            expected,
        );
    }
}
