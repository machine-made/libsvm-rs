// SPDX-License-Identifier: BSD-3-Clause
//! LIBSVM `svm-train` command-line tool.
#![expect(
    clippy::indexing_slicing,
    reason = "A command-line tool reports bad input through its exit status"
)]
#![expect(
    clippy::arithmetic_side_effects,
    reason = "A command-line tool reports bad input through its exit status"
)]
#![expect(
    clippy::exit,
    reason = "A command-line tool ends with the exit status of the C tool"
)]
#![forbid(unsafe_code)]

use libsvm_rs::cross_validation::svm_cross_validation;
use libsvm_rs::io::{format_g, load_problem_from_reader_with_options, save_model};
use libsvm_rs::train::svm_train;
use libsvm_rs::{
    KernelType, LoadOptions, Message, SvmError, SvmParameter, SvmProblem, SvmType,
    accuracy_percentage, check_parameter, regression_metrics,
};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::process;

/// Loads a file that the user named on the command line, without a size limit, as C does.
fn load_problem(path: &str) -> Result<SvmProblem, SvmError> {
    let reader = BufReader::new(File::open(path)?);
    load_problem_from_reader_with_options(reader, &LoadOptions::trusted_input())
}

/// Prints solver progress to standard output and warnings to standard error, as C does.
fn print_message(message: Message<'_>) {
    match message {
        Message::Progress(text) => say(format_args!("{text}")),
        Message::Warning(text) => complain(format_args!("{text}")),
    }
}

fn print_warning(message: Message<'_>) {
    if let Message::Warning(text) = message {
        complain(format_args!("{text}"));
    }
}

/// Prints to standard output. C also ignores a failed write here. A closed pipe ends the
/// C tool, but this tool continues, so that it still writes its result file. Progress marks
/// come without a line end, so each message is flushed, as in C.
fn say(text: fmt::Arguments<'_>) {
    let mut out = io::stdout();
    let _ = out.write_fmt(text).and_then(|()| out.flush());
}

/// Prints to standard error, and ignores a failed write for the same reason.
fn complain(text: fmt::Arguments<'_>) {
    let _ = io::stderr().write_fmt(text);
}

fn exit_with_help() -> ! {
    say(format_args!(
        "\
Usage: svm-train [options] training_set_file [model_file]
options:
-s svm_type : set type of SVM (default 0)
\t0 -- C-SVC\t\t(multi-class classification)
\t1 -- nu-SVC\t\t(multi-class classification)
\t2 -- one-class SVM
\t3 -- epsilon-SVR\t(regression)
\t4 -- nu-SVR\t\t(regression)
-t kernel_type : set type of kernel function (default 2)
\t0 -- linear: u'*v
\t1 -- polynomial: (gamma*u'*v + coef0)^degree
\t2 -- radial basis function: exp(-gamma*|u-v|^2)
\t3 -- sigmoid: tanh(gamma*u'*v + coef0)
\t4 -- precomputed kernel (kernel values in training_set_file)
-d degree : set degree in kernel function (default 3)
-g gamma : set gamma in kernel function (default 1/num_features)
-r coef0 : set coef0 in kernel function (default 0)
-c cost : set the parameter C of C-SVC, epsilon-SVR, and nu-SVR (default 1)
-n nu : set the parameter nu of nu-SVC, one-class SVM, and nu-SVR (default 0.5)
-p epsilon : set the epsilon in loss function of epsilon-SVR (default 0.1)
-m cachesize : set cache memory size in MB (default 100)
-e epsilon : set tolerance of termination criterion (default 0.001)
-h shrinking : whether to use the shrinking heuristics, 0 or 1 (default 1)
-b probability_estimates : whether to train a SVC or SVR model for probability estimates, 0 or 1 (default 0)
-wi weight : set the parameter C of class i to weight*C, for C-SVC (default 1)
-v n: n-fold cross validation mode
-q : quiet mode (no outputs)
"
    ));
    process::exit(1);
}

fn parse_flag_arg<'a>(args: &'a [String], i: &mut usize) -> &'a str {
    if *i >= args.len() {
        exit_with_help();
    }
    let value = &args[*i];
    *i += 1;
    value.as_str()
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep the command-line option parser in one place"
)]
fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut param = SvmParameter::default();
    let mut cross_validation = false;
    let mut nr_fold = 0usize;
    let mut quiet = false;

    let mut i = 1;
    while i < args.len() {
        if !args[i].starts_with('-') {
            break;
        }
        let flag = &args[i];

        // -q takes no argument
        if flag == "-q" {
            quiet = true;
            i += 1;
            continue;
        }

        // All other flags consume the next argument
        i += 1;
        let value = parse_flag_arg(&args, &mut i);

        if flag.starts_with("-w") && flag.len() > 2 {
            // -wi weight: class label is in flag[2..]
            let label: i32 = flag[2..].parse().unwrap_or_else(|_| {
                complain(format_args!("Unknown option: {flag}\n"));
                exit_with_help();
            });
            let weight: f64 = value.parse().unwrap_or_else(|_| {
                complain(format_args!("Unknown option: {flag}\n"));
                exit_with_help();
            });
            param.weight.push((label, weight));
        } else if flag.len() < 2 {
            complain(format_args!("Unknown option: {flag}\n"));
            exit_with_help();
        } else {
            match flag.as_bytes()[1] {
                b's' => {
                    param.svm_type = match value.parse::<i32>().unwrap_or(-1) {
                        0 => SvmType::CSvc,
                        1 => SvmType::NuSvc,
                        2 => SvmType::OneClass,
                        3 => SvmType::EpsilonSvr,
                        4 => SvmType::NuSvr,
                        _ => exit_with_help(),
                    };
                }
                b't' => {
                    param.kernel_type = match value.parse::<i32>().unwrap_or(-1) {
                        0 => KernelType::Linear,
                        1 => KernelType::Polynomial,
                        2 => KernelType::Rbf,
                        3 => KernelType::Sigmoid,
                        4 => KernelType::Precomputed,
                        _ => exit_with_help(),
                    };
                }
                b'd' => {
                    param.degree = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'g' => {
                    param.gamma = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'r' => {
                    param.coef0 = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'c' => {
                    param.c = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'n' => {
                    param.nu = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'p' => {
                    param.p = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'm' => {
                    param.cache_size = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'e' => {
                    param.eps = value.parse().unwrap_or_else(|_| exit_with_help());
                }
                b'h' => {
                    param.shrinking = value.parse::<i32>().unwrap_or(1) != 0;
                }
                b'b' => {
                    param.probability = value.parse::<i32>().unwrap_or(0) != 0;
                }
                b'v' => {
                    cross_validation = true;
                    nr_fold = value.parse().unwrap_or(0);
                    if nr_fold < 2 {
                        complain(format_args!("n-fold cross validation: n must >= 2\n"));
                        exit_with_help();
                    }
                }
                _ => {
                    complain(format_args!("Unknown option: {flag}\n"));
                    exit_with_help();
                }
            }
        }
    }

    // Remaining: training_set_file [model_file]
    if i >= args.len() {
        exit_with_help();
    }
    let input_file = &args[i];
    let model_file = if i + 1 < args.len() {
        args[i + 1].clone()
    } else {
        let base = Path::new(input_file)
            .file_name()
            .unwrap_or_default()
            .to_str()
            .unwrap_or("output");
        format!("{base}.model")
    };

    // Load problem
    let problem = load_problem(input_file).unwrap_or_else(|e| {
        complain(format_args!("can't open input file {input_file}: {e}\n"));
        process::exit(1);
    });

    // Auto-set gamma = 1/num_features
    if param.gamma == 0.0 {
        let max_index = problem
            .instances
            .iter()
            .flat_map(|inst| inst.iter())
            .map(|n| n.index)
            .max()
            .unwrap_or(0);
        if max_index > 0 {
            param.gamma = 1.0 / f64::from(max_index);
        }
    }

    // As in C, `-q` stops the progress text and keeps the warnings.
    libsvm_rs::set_message_handler(Some(if quiet { print_warning } else { print_message }));

    // Validate
    if let Err(e) = check_parameter(&problem, &param) {
        complain(format_args!("ERROR: {e}\n"));
        process::exit(1);
    }

    if cross_validation {
        if let Err(err) = do_cross_validation(&problem, &param, nr_fold) {
            complain(format_args!(
                "can't write the cross-validation result: {err}\n"
            ));
            process::exit(1);
        }
    } else {
        let model = svm_train(&problem, &param);
        save_model(Path::new(&model_file), &model).unwrap_or_else(|e| {
            complain(format_args!("can't save model to file {model_file}: {e}\n"));
            process::exit(1);
        });
    }
}

/// Prints the result. This run writes no file, so a failed write is an error.
fn do_cross_validation(
    problem: &libsvm_rs::SvmProblem,
    param: &SvmParameter,
    nr_fold: usize,
) -> io::Result<()> {
    let mut out = io::stdout();
    let target = svm_cross_validation(problem, param, nr_fold);
    if matches!(param.svm_type, SvmType::EpsilonSvr | SvmType::NuSvr) {
        let (mse, r2) = regression_metrics(&target, &problem.labels);
        writeln!(
            out,
            "Cross Validation Mean squared error = {}",
            format_g(mse)
        )?;
        writeln!(
            out,
            "Cross Validation Squared correlation coefficient = {}",
            format_g(r2)
        )?;
    } else {
        let correct = accuracy_percentage(&target, &problem.labels);
        writeln!(out, "Cross Validation Accuracy = {}%", format_g(correct))?;
    }
    out.flush()
}
