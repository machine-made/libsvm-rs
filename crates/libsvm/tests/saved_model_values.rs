// SPDX-License-Identifier: BSD-3-Clause
//! A saved model keeps support-vector values that end in zeros.

use libsvm_rs::io::{load_model_from_reader, save_model_to_writer};
use libsvm_rs::predict::predict;
use libsvm_rs::train::svm_train;
use libsvm_rs::{SvmNode, SvmParameter, SvmProblem};
use std::error::Error;

#[test]
fn saved_model_keeps_support_vector_values_with_trailing_zeros() -> Result<(), Box<dyn Error>> {
    let problem = SvmProblem {
        labels: vec![-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        instances: [1e7, 2e7, 3e7, 6e7, 7e7, 8e7]
            .into_iter()
            .map(|value| vec![SvmNode { index: 1, value }])
            .collect(),
    };
    let param = SvmParameter {
        gamma: 1e-15,
        ..SvmParameter::default()
    };
    let model = svm_train(&problem, &param);
    let mut saved = Vec::new();
    save_model_to_writer(&mut saved, &model)?;
    let loaded = load_model_from_reader(saved.as_slice())?;

    // Zero tolerance: these whole numbers fit in the 8 digits of the file, and a label is one too.
    assert_eq!(model.sv, loaded.sv);
    for x in &problem.instances {
        assert_eq!(
            predict(&model, x).to_bits(),
            predict(&loaded, x).to_bits(),
            "prediction for {x:?}"
        );
    }
    Ok(())
}
