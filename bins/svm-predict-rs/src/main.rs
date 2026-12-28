// SPDX-License-Identifier: BSD-3-Clause
//! LIBSVM `svm-predict` command-line tool.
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

use libsvm_rs::io::{
    format_17g, format_g, load_model_from_reader_with_options,
    load_problem_from_reader_with_options,
};
use libsvm_rs::predict::{predict_batch, predict_probability_batch};
use libsvm_rs::{
    LoadOptions, Message, SvmError, SvmModel, SvmProblem, SvmType, regression_metrics,
    set_message_handler, svm_check_probability_model,
};
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Write};
use std::process;

/// Rows that are predicted before their results are written, so that few results wait in memory.
const ROWS_AT_ONCE: usize = 4096;

// The user named both files on the command line, so neither has a size limit, as in C.
fn load_model(path: &str) -> Result<SvmModel, SvmError> {
    let reader = BufReader::new(File::open(path)?);
    load_model_from_reader_with_options(reader, &LoadOptions::trusted_input())
}

fn load_problem(path: &str) -> Result<SvmProblem, SvmError> {
    let reader = BufReader::new(File::open(path)?);
    load_problem_from_reader_with_options(reader, &LoadOptions::trusted_input())
}

/// Prints to standard output. C also ignores a failed write here. A closed pipe ends the
/// C tool, but this tool continues, so that it still writes its result file.
fn say(text: fmt::Arguments<'_>) {
    let _ = io::stdout().write_fmt(text);
}

/// Prints to standard error, and ignores a failed write for the same reason.
fn complain(text: fmt::Arguments<'_>) {
    let _ = io::stderr().write_fmt(text);
}

fn exit_with_help() -> ! {
    say(format_args!(
        "\
Usage: svm-predict [options] test_file model_file output_file
options:
-b probability_estimates: whether to predict probability estimates, 0 or 1 (default 0); for one-class SVM only 0 is supported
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

fn write_or_exit(result: io::Result<()>, output_file: &str) {
    result.unwrap_or_else(|e| {
        complain(format_args!("can't write output file {output_file}: {e}\n"));
        process::exit(1);
    });
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep the command-line option parser in one place"
)]
#[expect(
    clippy::cast_precision_loss,
    reason = "A command-line tool prints accuracy as a percent"
)]
#[expect(
    clippy::single_match_else,
    reason = "Keep the C branch order for comparison with the original"
)]
fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut predict_prob = false;
    let mut quiet = false;

    let mut i = 1;
    while i < args.len() {
        if !args[i].starts_with('-') {
            break;
        }
        let flag = &args[i];

        if flag == "-q" {
            quiet = true;
            i += 1;
            continue;
        }

        i += 1;
        let value = parse_flag_arg(&args, &mut i);

        if flag.len() < 2 {
            complain(format_args!("Unknown option: {flag}\n"));
            exit_with_help();
        }
        match flag.as_bytes()[1] {
            b'b' => {
                predict_prob = value.parse::<i32>().unwrap_or(0) != 0;
            }
            _ => {
                complain(format_args!("Unknown option: {flag}\n"));
                exit_with_help();
            }
        }
    }

    // Need exactly 3 remaining args: test_file model_file output_file
    if i + 2 >= args.len() {
        exit_with_help();
    }
    let test_file = &args[i];
    let model_file = &args[i + 1];
    let output_file = &args[i + 2];

    // As in C, `-q` stops the messages of this tool and keeps those of the library.
    set_message_handler(Some(|message| match message {
        Message::Progress(text) => say(format_args!("{text}")),
        Message::Warning(text) => complain(format_args!("{text}")),
    }));

    // Load model
    let model = load_model(model_file).unwrap_or_else(|e| {
        complain(format_args!("can't open model file {model_file}: {e}\n"));
        process::exit(1);
    });

    // Check probability support. The notice comes before the predictions, as C shows it on a
    // terminal. When C writes both to one pipe, its buffer puts the notice last.
    if predict_prob {
        if !svm_check_probability_model(&model) {
            complain(format_args!(
                "Model does not support probability estimates\n"
            ));
            process::exit(1);
        }
    } else if svm_check_probability_model(&model) && !quiet {
        say(format_args!(
            "Model supports probability estimates, but disabled in prediction.\n"
        ));
    }

    // Load test data
    let problem = load_problem(test_file).unwrap_or_else(|e| {
        complain(format_args!("can't open input file {test_file}: {e}\n"));
        process::exit(1);
    });

    // Open output file
    let out = File::create(output_file).unwrap_or_else(|e| {
        complain(format_args!("can't open output file {output_file}: {e}\n"));
        process::exit(1);
    });
    let mut out = BufWriter::new(out);

    let svm_type = model.param.svm_type;

    // Print probability header / SVR info
    if predict_prob {
        if matches!(svm_type, SvmType::EpsilonSvr | SvmType::NuSvr) {
            if !quiet {
                let sigma = model.svr_probability().unwrap_or(0.0);
                say(format_args!(
                    "Prob. model for test data: target value = predicted value + z,\n\
                     z: Laplace distribution e^(-|z|/sigma)/(2sigma),sigma={}\n",
                    format_g(sigma)
                ));
            }
        } else if svm_type == SvmType::OneClass {
            write_or_exit(writeln!(out, "label normal outlier"), output_file);
        } else {
            // Classification header
            write_or_exit(write!(out, "labels"), output_file);
            for &lab in &model.label {
                write_or_exit(write!(out, " {lab}"), output_file);
            }
            write_or_exit(writeln!(out), output_file);
        }
    }

    // Predict and write part by part. The results have the same bits as row by row.
    let use_probability_output =
        predict_prob && matches!(svm_type, SvmType::CSvc | SvmType::NuSvc | SvmType::OneClass);

    let mut predictions: Vec<f64> = Vec::with_capacity(problem.instances.len());
    for rows in problem.instances.chunks(ROWS_AT_ONCE) {
        if use_probability_output {
            let results = predict_probability_batch(&model, rows).unwrap_or_else(|| {
                complain(format_args!("probability prediction failed\n"));
                process::exit(1);
            });
            for (label, probs) in results {
                write_or_exit(write!(out, "{}", format_g(label)), output_file);
                for p in probs {
                    write_or_exit(write!(out, " {}", format_g(p)), output_file);
                }
                write_or_exit(writeln!(out), output_file);
                predictions.push(label);
            }
        } else {
            for label in predict_batch(&model, rows) {
                write_or_exit(writeln!(out, "{}", format_17g(label)), output_file);
                predictions.push(label);
            }
        }
    }

    // Dropping the writer would discard the last write error, such as a full disk.
    write_or_exit(out.flush(), output_file);

    if !quiet {
        if matches!(svm_type, SvmType::EpsilonSvr | SvmType::NuSvr) {
            let (mse, r2) = regression_metrics(&predictions, &problem.labels);
            say(format_args!(
                "Mean squared error = {} (regression)\n",
                format_g(mse)
            ));
            say(format_args!(
                "Squared correlation coefficient = {} (regression)\n",
                format_g(r2)
            ));
        } else {
            let total = problem.labels.len();
            #[expect(
                clippy::float_cmp,
                reason = "Predicted labels are compared with class labels copied from the input"
            )]
            let correct = predictions
                .iter()
                .zip(problem.labels.iter())
                .filter(|&(&p, &l)| p == l)
                .count();
            say(format_args!(
                "Accuracy = {}% ({}/{}) (classification)\n",
                format_g(100.0 * correct as f64 / total as f64),
                correct,
                total
            ));
        }
    }
}
