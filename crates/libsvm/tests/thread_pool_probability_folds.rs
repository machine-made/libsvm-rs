// SPDX-License-Identifier: BSD-3-Clause
//! With the `rayon` feature, a cross-validation with probabilities trains its folds one after
//! the other, because they share one sequence of random numbers.
//!
//! Folds at the same time give other numbers only when two threads really run together, so a
//! machine with one free core would hide the fault. Whether the thread pool has started shows
//! it on every machine. A one-class training draws no folds of its own, which would start the
//! pool as well.
//!
//! This file has one test, because the pool belongs to the whole process.

#![cfg(feature = "rayon")]

use libsvm_rs::cross_validation::svm_cross_validation;
use libsvm_rs::{SvmNode, SvmParameter, SvmProblem, SvmType};

#[test]
fn folds_with_probabilities_do_not_start_the_global_pool() {
    let problem = SvmProblem {
        labels: vec![1.0; 6],
        instances: [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
            .map(|value| vec![SvmNode { index: 1, value }])
            .to_vec(),
    };
    let param = SvmParameter {
        svm_type: SvmType::OneClass,
        gamma: 1.0,
        probability: true,
        ..Default::default()
    };
    assert_eq!(svm_cross_validation(&problem, &param, 3).len(), 6);

    // This call fails when something has started the pool before.
    let started = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global();
    assert!(started.is_ok(), "{started:?}");
}
