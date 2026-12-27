// SPDX-License-Identifier: BSD-3-Clause
//! Time training and prediction on fixed LIBSVM problems.

#![expect(clippy::expect_used, reason = "A benchmark loads a fixed dataset")]

use criterion::{Criterion, criterion_group, criterion_main};
use libsvm_rs::io::load_problem;
use libsvm_rs::predict::predict;
use libsvm_rs::train::svm_train;
use libsvm_rs::{KernelType, SvmNode, SvmParameter, SvmProblem, SvmType};
use std::hint::black_box;
use std::path::Path;

fn load_heart_scale() -> libsvm_rs::SvmProblem {
    let path = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/heart_scale"
    ));
    load_problem(path).expect("failed to load heart_scale dataset")
}

fn bench_train_rbf(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    let problem = load_heart_scale();
    let param = SvmParameter {
        svm_type: SvmType::CSvc,
        kernel_type: KernelType::Rbf,
        gamma: 1.0 / 13.0,
        ..Default::default()
    };

    c.bench_function("train_rbf", |b| {
        b.iter(|| svm_train(black_box(&problem), black_box(&param)));
    });
}

fn bench_train_linear(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    let problem = load_heart_scale();
    let param = SvmParameter {
        svm_type: SvmType::CSvc,
        kernel_type: KernelType::Linear,
        ..Default::default()
    };

    c.bench_function("train_linear", |b| {
        b.iter(|| svm_train(black_box(&problem), black_box(&param)));
    });
}

/// Train on 3,000 dense rows of 200 features, where kernel columns dominate the time.
///
/// Run it with `--features rayon` and different values of `RAYON_NUM_THREADS`.
fn bench_train_large(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    let mut state = 1_u64;
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        f64::from(u32::try_from(state >> 40).unwrap_or(0)) / f64::from(1_u32 << 24)
    };
    let mut problem = SvmProblem {
        labels: Vec::new(),
        instances: Vec::new(),
    };
    for _ in 0..3_000 {
        let row: Vec<SvmNode> = (1..=200)
            .map(|index| SvmNode {
                index,
                value: draw(),
            })
            .collect();
        let sum: f64 = row.iter().take(20).map(|node| node.value).sum();
        problem
            .labels
            .push(if sum + draw() > 10.5 { 1.0 } else { -1.0 });
        problem.instances.push(row);
    }
    let param = SvmParameter {
        gamma: 0.01,
        ..Default::default()
    };

    let mut group = c.benchmark_group("large");
    group.sample_size(10);
    group.bench_function("train_rbf", |b| {
        b.iter(|| svm_train(black_box(&problem), black_box(&param)));
    });
    group.finish();
}

fn bench_predict(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    let problem = load_heart_scale();
    let param = SvmParameter {
        gamma: 1.0 / 13.0,
        ..Default::default()
    };
    let model = svm_train(&problem, &param);

    c.bench_function("predict_all", |b| {
        b.iter(|| {
            for instance in &problem.instances {
                let _ = predict(black_box(&model), black_box(instance));
            }
        });
    });
}

fn bench_train_with_probability(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    let problem = load_heart_scale();
    let param = SvmParameter {
        gamma: 1.0 / 13.0,
        probability: true,
        ..Default::default()
    };

    c.bench_function("train_with_probability", |b| {
        b.iter(|| svm_train(black_box(&problem), black_box(&param)));
    });
}

fn load_housing_scale() -> libsvm_rs::SvmProblem {
    let path = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/housing_scale"
    ));
    load_problem(path).expect("failed to load housing_scale dataset")
}

fn bench_svr(c: &mut Criterion, name: &str, svm_type: SvmType, kernel_type: KernelType) {
    let problem = load_housing_scale();
    let param = SvmParameter {
        svm_type,
        kernel_type,
        ..Default::default()
    };

    c.bench_function(name, |b| {
        b.iter(|| svm_train(black_box(&problem), black_box(&param)));
    });
}

fn bench_svr_epsilon_linear(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    bench_svr(
        c,
        "svr_epsilon_linear",
        SvmType::EpsilonSvr,
        KernelType::Linear,
    );
}

fn bench_svr_epsilon_rbf(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    bench_svr(c, "svr_epsilon_rbf", SvmType::EpsilonSvr, KernelType::Rbf);
}

fn bench_svr_nu_linear(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    bench_svr(c, "svr_nu_linear", SvmType::NuSvr, KernelType::Linear);
}

fn bench_svr_nu_rbf(c: &mut Criterion) {
    libsvm_rs::set_quiet(true);
    bench_svr(c, "svr_nu_rbf", SvmType::NuSvr, KernelType::Rbf);
}

criterion_group!(
    benches,
    bench_train_rbf,
    bench_train_linear,
    bench_train_large,
    bench_predict,
    bench_train_with_probability,
    bench_svr_epsilon_linear,
    bench_svr_epsilon_rbf,
    bench_svr_nu_linear,
    bench_svr_nu_rbf
);
criterion_main!(benches);
