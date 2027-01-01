// SPDX-License-Identifier: BSD-3-Clause
//! Small random problems whose complete training must equal C LIBSVM 3.37 in every digit.
//!
//! `c_cases/cases.txt` holds the problems and `c_cases/expected.txt` the output of
//! `scripts/c_cases.cpp`, which runs C. Together the problems reveal faults in the solver, the
//! shrinking and the probability fits that no other test noticed. Add new cases at the end: the
//! cases share one sequence of random numbers, so the place of a case changes its result.
//!
//! The C program takes `tanh` from the system. Since glibc 2.44, `tanh` is correctly rounded, which
//! changes the last digits of a few cases with the sigmoid kernel, in C as in Rust.
//! `c_cases/expected_rounded_tanh.txt` holds the output of C for these cases on such a system.

#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]

use libsvm_rs::io::{format_17g, load_problem_from_reader, save_model_to_writer};
use libsvm_rs::predict::{predict_probability, predict_values};
use libsvm_rs::train::svm_train;
use libsvm_rs::{KernelType, Message, SvmParameter, SvmType, check_parameter, set_message_handler};
use std::hint::black_box;
use std::sync::Mutex;

/// The progress messages of the current training.
static MESSAGES: Mutex<String> = Mutex::new(String::new());

fn record(message: Message<'_>) {
    if let Message::Progress(text) = message {
        MESSAGES.lock().unwrap().push_str(text);
    }
}

fn parameters(options: &str) -> SvmParameter {
    let mut param = SvmParameter::default();
    let words: Vec<&str> = options.split_whitespace().collect();
    let (pairs, rest) = words.as_chunks::<2>();
    assert!(rest.is_empty(), "an option has no value: {options}");
    for [name, value] in pairs {
        match *name {
            "-s" => {
                param.svm_type = match *value {
                    "0" => SvmType::CSvc,
                    "1" => SvmType::NuSvc,
                    "2" => SvmType::OneClass,
                    "3" => SvmType::EpsilonSvr,
                    _ => SvmType::NuSvr,
                }
            }
            "-t" => {
                param.kernel_type = match *value {
                    "0" => KernelType::Linear,
                    "1" => KernelType::Polynomial,
                    "2" => KernelType::Rbf,
                    _ => KernelType::Sigmoid,
                }
            }
            "-d" => param.degree = value.parse().unwrap(),
            "-g" => param.gamma = value.parse().unwrap(),
            "-r" => param.coef0 = value.parse().unwrap(),
            "-c" => param.c = value.parse().unwrap(),
            "-e" => param.eps = value.parse().unwrap(),
            "-p" => param.p = value.parse().unwrap(),
            "-n" => param.nu = value.parse().unwrap(),
            "-h" => param.shrinking = *value == "1",
            "-m" => param.cache_size = value.parse().unwrap(),
            "-b" => param.probability = *value == "1",
            weight => {
                let label = weight.strip_prefix("-w").unwrap().parse().unwrap();
                param.weight.push((label, value.parse().unwrap()));
            }
        }
    }
    param
}

/// Everything that `scripts/c_cases.cpp` prints for one problem.
fn output(options: &str, rows: &str) -> String {
    let param = parameters(options);
    let problem = load_problem_from_reader(rows.as_bytes()).unwrap();
    check_parameter(&problem, &param).unwrap();
    MESSAGES.lock().unwrap().clear();
    let model = svm_train(&problem, &param);
    let mut text = MESSAGES.lock().unwrap().clone().into_bytes();
    save_model_to_writer(&mut text, &model).unwrap();
    let mut text = String::from_utf8(text).unwrap();
    for row in &problem.instances {
        let mut values = vec![0.0; model.rho.len()];
        let _ = predict_values(&model, row, &mut values);
        for value in values {
            text.push_str(&format_17g(value));
            text.push(' ');
        }
        if let Some((label, chances)) = predict_probability(&model, row) {
            text.push_str("| ");
            text.push_str(&format_17g(label));
            for chance in chances {
                text.push(' ');
                text.push_str(&format_17g(chance));
            }
        }
        text.push('\n');
    }
    text
}

/// The blocks of a file, each without its line `case N`.
fn blocks(text: &str) -> Vec<String> {
    let text = text.replace("\r\n", "\n");
    let mut blocks = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("case ") {
            let options = rest.split_once(' ').map_or("", |(_, options)| options);
            blocks.push(format!("{options}\n"));
        } else {
            let block: &mut String = blocks.last_mut().unwrap();
            block.push_str(line);
            block.push('\n');
        }
    }
    blocks
}

/// Whether `tanh` of this system is correctly rounded, as in glibc since 2.44.
///
/// Before, glibc gave 0.12435300177159619 here, with and without fused multiply-add. The choice
/// depends on `tanh` alone and never on a result of the library.
fn tanh_is_rounded() -> bool {
    black_box(0.125_f64).tanh().to_bits() == 0.124_353_001_771_596_21_f64.to_bits()
}

/// The output of C for all cases on this system.
fn expected_blocks(cases: &[String]) -> Vec<String> {
    let mut expected = blocks(include_str!("c_cases/expected.txt"));
    let rounded = include_str!("c_cases/expected_rounded_tanh.txt");
    let numbers: Vec<usize> = rounded
        .lines()
        .filter_map(|line| line.strip_prefix("case "))
        .map(|number| number.parse().unwrap())
        .collect();
    assert_eq!(numbers, [29, 30, 32, 34]);
    for (number, block) in numbers.into_iter().zip(blocks(rounded)) {
        let index = number.checked_sub(1).unwrap();
        let options = cases.get(index).unwrap();
        assert!(options.contains("-t 3"), "case {number} has no tanh");
        let stored = expected.get_mut(index).unwrap();
        assert_ne!(*stored, block, "case {number} needs no second output");
        if tanh_is_rounded() {
            *stored = block;
        }
    }
    expected
}

/// Replace the probability of C for decision values equal to the highest density mark.
///
/// C returns 0 there, and 0.999 for every value above the mark. This library returns 0.999 for
/// both on purpose, see docs/MIGRATION.md. Returns the number of replaced rows.
fn replace_highest_mark(expected: &mut String) -> usize {
    let Some((_, marks)) = expected.split_once("\nprob_density_marks ") else {
        return 0;
    };
    let highest = marks.lines().next().unwrap().split(' ').nth(9).unwrap();
    let in_c = format!("\n{highest} | 1 0 1\n");
    let here = format!("\n{highest} | 1 0.999 {}\n", format_17g(1.0 - 0.999));
    let mut replaced = 0_usize;
    // Rows that follow each other share a line end, so each pass replaces one row.
    while expected.contains(&in_c) {
        *expected = expected.replacen(&in_c, &here, 1);
        replaced = replaced.saturating_add(1);
    }
    replaced
}

/// All cases run in one test and in the order of the file, as in C.
#[test]
fn small_problems_train_and_predict_like_c() {
    let cases = blocks(include_str!("c_cases/cases.txt"));
    let mut expected = expected_blocks(&cases);
    // Only case 50 has such rows: 20 of its 60 rows are the same point.
    let replaced: Vec<(usize, usize)> = (1_usize..)
        .zip(&mut expected)
        .map(|(number, block)| (number, replace_highest_mark(block)))
        .filter(|&(_, rows)| rows > 0)
        .collect();
    assert_eq!(replaced, [(50, 20)]);
    assert_eq!(cases.len(), expected.len());
    assert!(cases.len() > 40);
    set_message_handler(Some(record));
    let mut compared = 0_usize;
    for (number, (case, expected)) in (1_usize..).zip(cases.iter().zip(&expected)) {
        let (options, rows) = case.split_once('\n').unwrap();
        // The other cases need `exp`, `tanh` or `rand`, which differ between systems.
        let everywhere =
            !options.contains("-t 2") && !options.contains("-t 3") && !options.contains("-b 1");
        if everywhere
            || cfg!(all(
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ))
        {
            let (_, expected) = expected.split_once('\n').unwrap();
            let text = output(options, rows);
            // With threads, the messages of several folds arrive in any order.
            let start = if cfg!(feature = "rayon") && options.contains("-b 1") {
                "svm_type "
            } else {
                ""
            };
            assert_eq!(
                text.split_at(text.find(start).unwrap()).1,
                expected.split_at(expected.find(start).unwrap()).1,
                "case {number}: {options}"
            );
            compared = compared.saturating_add(1);
        }
    }
    assert!(compared >= 20);
}
