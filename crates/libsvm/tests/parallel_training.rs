// SPDX-License-Identifier: BSD-3-Clause
//! With the `rayon` feature, training on several threads gives the same model, bit for bit.

#![cfg(feature = "rayon")]

use libsvm_rs::io::save_model_to_writer;
use libsvm_rs::train::svm_train;
use libsvm_rs::{KernelType, SvmNode, SvmParameter, SvmProblem, SvmType};
use std::error::Error;

/// Rows long and numerous enough that one kernel column is split between workers.
fn problem(svm_type: SvmType) -> SvmProblem {
    let mut state = 1_u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        f64::from(u32::try_from(state >> 40).unwrap_or(0)) / f64::from(1_u32 << 24)
    };
    let mut labels = Vec::new();
    let mut instances = Vec::new();
    for _ in 0..700 {
        let row: Vec<SvmNode> = (1..=150)
            .map(|index| SvmNode {
                index,
                value: draw(),
            })
            .collect();
        let sum: f64 = row.iter().take(20).map(|node| node.value).sum();
        labels.push(match svm_type {
            SvmType::EpsilonSvr | SvmType::NuSvr => sum + draw(),
            _ if sum + draw() > 10.5 => 1.0,
            _ => -1.0,
        });
        instances.push(row);
    }
    SvmProblem { labels, instances }
}

#[test]
fn model_text_is_equal_for_1_and_4_threads() -> Result<(), Box<dyn Error>> {
    let kernels = [
        KernelType::Linear,
        KernelType::Polynomial,
        KernelType::Rbf,
        KernelType::Sigmoid,
        KernelType::Rbf,
    ];
    let types = [
        SvmType::CSvc,
        SvmType::NuSvc,
        SvmType::OneClass,
        SvmType::EpsilonSvr,
        SvmType::NuSvr,
    ];
    for (svm_type, kernel_type) in types.into_iter().zip(kernels) {
        let problem = problem(svm_type);
        let param = SvmParameter {
            svm_type,
            kernel_type,
            gamma: 0.01,
            // Too small for every column, so columns are computed again after shrinking.
            cache_size: 1.0,
            eps: 0.01,
            ..Default::default()
        };
        let mut models = Vec::new();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            let model = pool.install(|| svm_train(&problem, &param));
            let mut text = Vec::new();
            save_model_to_writer(&mut text, &model)?;
            models.push(text);
        }
        assert!(models.iter().all(|text| text.len() > 1_000));
        assert!(
            models.windows(2).all(|pair| pair.first() == pair.last()),
            "{svm_type:?} with {kernel_type:?} differs between 1 and 4 threads"
        );
    }
    Ok(())
}
