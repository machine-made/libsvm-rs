// SPDX-License-Identifier: BSD-3-Clause
//! Check svm-train command-line flags.

#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "../../../tests/cli_flag_helpers.rs"]
mod cli_flag_helpers;

use cli_flag_helpers::shuffle_flag_chunks;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
const REFERENCE_INPUT: &str = "1 1:0.1 2:1.3\n1 1:0.5 2:1.6\n1 1:0.8 2:0.9\n1 1:1.2 2:1.2\n-1 1:-0.4 2:-1.1\n-1 1:-0.9 2:-0.7\n-1 1:-1.5 2:-1.6\n-1 1:-1.2 2:-1.0\n";

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn data_file(name: &str) -> PathBuf {
    workspace_root().join("data").join(name)
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let dir = workspace_root()
        .join(".tmp")
        .join("cli-tests")
        .join(format!("{}-{}-{}", tag, std::process::id(), id));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn bin_path() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_svm-train-rs"))
}

#[test]
fn no_args_prints_help_and_exits_nonzero() {
    let output = Command::new(bin_path()).output().unwrap();
    assert!(!output.status.success());

    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Usage: svm-train"));
}

#[test]
fn cross_validation_requires_at_least_two_folds() {
    let output = Command::new(bin_path())
        .arg("-v")
        .arg("1")
        .arg(data_file("heart_scale"))
        .output()
        .unwrap();
    assert!(!output.status.success());

    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("n-fold cross validation: n must >= 2"));
}

#[test]
fn training_writes_model_file() {
    let dir = unique_tmp_dir("svm-train");
    let model_path = dir.join("heart.model");

    let output = Command::new(bin_path())
        .arg("-q")
        .arg(data_file("heart_scale"))
        .arg(&model_path)
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    assert!(model_path.exists());

    let content = fs::read_to_string(&model_path).unwrap();
    assert!(content.contains("svm_type"));
    assert!(content.contains("SV"));
}

#[test]
fn polynomial_training_matches_libsvm_reference_model() {
    // Expected model comes from vendor/libsvm/svm-train with the same options.
    // The data exercises weighted classes, a polynomial kernel, and shrinking off.
    let dir = unique_tmp_dir("svm-train-reference");
    let data_path = dir.join("input");
    let model_path = dir.join("model");
    fs::write(&data_path, REFERENCE_INPUT).unwrap();

    let output = Command::new(bin_path())
        .args([
            "-q", "-t", "1", "-d", "2", "-g", "0.5", "-r", "0.2", "-c", "2", "-e", "0.0001", "-h",
            "0", "-w1", "1.5",
        ])
        .arg(&data_path)
        .arg(&model_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        fs::read_to_string(model_path).unwrap(),
        "svm_type c_svc\nkernel_type polynomial\ndegree 2\ngamma 0.5\ncoef0 0.20000000000000001\nnr_class 2\ntotal_sv 4\nrho 0.12816274702894895\nlabel 1 -1\nnr_sv 2 2\nSV\n0.47615121431800317 1:0.1 2:1.3 \n1.4180701117783066 1:0.8 2:0.9 \n-0.97579265781435742 1:-0.4 2:-1.1 \n-0.91842866828195246 1:-0.9 2:-0.7 \n"
    );
}

#[test]
fn regression_probability_matches_libsvm_reference_model() {
    // Expected model comes from vendor/libsvm/svm-train with the same options.
    let dir = unique_tmp_dir("svm-train-svr-reference");
    let data_path = dir.join("input");
    let model_path = dir.join("model");
    fs::write(&data_path, REFERENCE_INPUT).unwrap();

    let output = Command::new(bin_path())
        .args([
            "-q", "-s", "3", "-t", "0", "-c", "2", "-p", "0.3", "-b", "1",
        ])
        .arg(&data_path)
        .arg(&model_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let actual = fs::read_to_string(model_path).unwrap();
    let expected = "svm_type epsilon_svr\nkernel_type linear\nnr_class 2\ntotal_sv 4\nrho 0.01162363962744291\nprobA 0.27311474116086182\nSV\n0.59815102956773325 1:0.1 2:1.3 \n0.23594444169633061 1:0.8 2:0.9 \n-2 1:-0.9 2:-0.7 \n1.1659045287359362 1:-1.5 2:-1.6 \n";
    let actual_lines: Vec<_> = actual.lines().collect();
    let expected_lines: Vec<_> = expected.lines().collect();
    assert_eq!(actual_lines.len(), expected_lines.len());
    for (actual_line, expected_line) in actual_lines.iter().zip(expected_lines) {
        if expected_line.starts_with("probA ") {
            let prob_a: f64 = actual_line.strip_prefix("probA ").unwrap().parse().unwrap();
            assert!(prob_a.is_finite() && prob_a > 0.0);
            // Linux uses the same glibc random sequence as the C reference.
            // Other platforms use different cross-validation fold sequences.
            #[cfg(target_os = "linux")]
            assert_eq!(*actual_line, expected_line);
        } else {
            assert_eq!(*actual_line, expected_line);
        }
    }
}

#[test]
fn nu_svc_sigmoid_matches_libsvm_reference_model() {
    // Expected model comes from vendor/libsvm/svm-train with the same options.
    let dir = unique_tmp_dir("svm-train-nu-reference");
    let data_path = dir.join("input");
    let model_path = dir.join("model");
    fs::write(&data_path, REFERENCE_INPUT).unwrap();

    let output = Command::new(bin_path())
        .args([
            "-q", "-s", "1", "-n", "0.3", "-t", "3", "-g", "0.5", "-r", "0.2",
        ])
        .arg(&data_path)
        .arg(&model_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        fs::read_to_string(model_path).unwrap(),
        "svm_type nu_svc\nkernel_type sigmoid\ngamma 0.5\ncoef0 0.20000000000000001\nnr_class 2\ntotal_sv 4\nrho -0.0034400750026804855\nlabel 1 -1\nnr_sv 2 2\nSV\n0.73772074149517419 1:0.1 2:1.3 \n0.14754414829903481 1:0.8 2:0.9 \n-0.14754414829903481 1:-0.4 2:-1.1 \n-0.73772074149517419 1:-0.9 2:-0.7 \n"
    );
}

#[test]
fn cross_validation_prints_accuracy() {
    let output = Command::new(bin_path())
        .arg("-q")
        .arg("-v")
        .arg("3")
        .arg(data_file("heart_scale"))
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Cross Validation Accuracy"));
}

#[test]
fn cross_validation_accepts_flag_order_variants() {
    let output = Command::new(bin_path())
        .arg("-v")
        .arg("3")
        .arg("-q")
        .arg(data_file("heart_scale"))
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Cross Validation Accuracy"));
}

#[test]
fn cross_validation_accepts_permuted_flag_chunk_order() {
    let mut orders = Vec::new();
    orders.push(vec!["-q", "-v", "3"]);
    orders.push(vec!["-v", "3", "-q"]);
    orders.push(vec!["-v", "3", "-q", "-h", "1"]);
    orders.push(vec!["-h", "1", "-v", "3", "-q"]);

    for flag_order in &orders {
        let output = Command::new(bin_path())
            .args(flag_order.iter().copied())
            .arg(data_file("heart_scale"))
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "flags {:?} failed, stderr: {}",
            flag_order,
            String::from_utf8(output.stderr).unwrap()
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("Cross Validation Accuracy"));
    }
}

#[test]
fn cross_validation_missing_fold_count_uses_help() {
    let output = Command::new(bin_path())
        .arg("-v")
        .arg(data_file("heart_scale"))
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Usage: svm-train"));
}

#[test]
fn bare_dash_prints_help_and_does_not_panic() {
    // A lone "-" has no flag letter; must not panic (was: as_bytes()[1] OOB).
    let output = Command::new(bin_path())
        .arg("-")
        .arg("/tmp/x")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("Usage: svm-train"),
        "expected usage, got: {stdout}"
    );
}

#[test]
fn random_cross_validation_flag_permutations() {
    let mut state = 0xA5A5_5A5A_FEED_F00Du64;
    let base_chunks: Vec<Vec<&str>> = vec![vec!["-q"], vec!["-v", "3"], vec!["-h", "1"]];

    for i in 0..10 {
        let mut chunks = base_chunks.clone();
        shuffle_flag_chunks(&mut chunks[..], &mut state);

        let mut command = Command::new(bin_path());
        for chunk in &chunks {
            command.args(chunk.iter().copied());
        }
        let output = command.arg(data_file("heart_scale")).output().unwrap();

        assert!(
            output.status.success(),
            "iteration {i}, seed {state}, stderr: {}",
            String::from_utf8(output.stderr).unwrap()
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("Cross Validation Accuracy"));
    }
}

#[test]
fn input_above_the_library_size_limit_trains() {
    // The library stops at 64 MiB by default. C has no limit, and neither has this tool.
    use std::io::Write;
    let dir = unique_tmp_dir("svm-train-large");
    let data_path = dir.join("large");
    let mut file = std::io::BufWriter::new(fs::File::create(&data_path).unwrap());
    let padding = " ".repeat(1024 * 1024);
    for row in 0..66 {
        let label = row % 2;
        writeln!(file, "{label} 1:{label}{padding}").unwrap();
    }
    file.flush().unwrap();
    drop(file);
    let output = Command::new(bin_path())
        .args(["-q", "-t", "0"])
        .arg(&data_path)
        .arg(dir.join("model"))
        .output()
        .unwrap();
    fs::remove_file(&data_path).unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
}

#[test]
fn values_that_are_not_numbers_are_rejected() {
    for (flags, message) in [
        (["-g", "nan"], "gamma must be finite, got NaN"),
        (["-g", "inf"], "gamma must be finite, got inf"),
        (["-c", "nan"], "C is not a number"),
        (["-e", "nan"], "eps is not a number"),
        (["-w1", "nan"], "weight of class 1 is not a number"),
    ] {
        let model = unique_tmp_dir("svm-train-nan").join("model");
        let output = Command::new(bin_path())
            .arg("-q")
            .args(flags)
            .arg(data_file("heart_scale"))
            .arg(&model)
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!output.status.success(), "flags: {flags:?}");
        assert!(
            stderr.contains(message),
            "flags: {flags:?}, stderr: {stderr}"
        );
        assert!(!model.exists());
    }
}

#[test]
fn progress_goes_to_stdout_and_quiet_keeps_warnings() {
    let dir = unique_tmp_dir("progress");
    let data = dir.join("data");
    fs::write(&data, "1 1:1\n-1 1:-1\n").unwrap();
    let progress = "*\noptimization finished, #iter = 1\nnu = 0.500000\n\
                    obj = -0.500000, rho = 0.000000\nnSV = 2, nBSV = 0\nTotal nSV = 2\n";
    let warning = "WARNING: class label 7 specified in weight is not found\n";

    for (quiet, expected) in [(false, progress), (true, "")] {
        let mut command = Command::new(bin_path());
        if quiet {
            command.arg("-q");
        }
        let output = command
            .args(["-t", "0", "-w7", "2"])
            .arg(&data)
            .arg(dir.join("model"))
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
        assert_eq!(String::from_utf8_lossy(&output.stderr), warning);
    }
    let _ = fs::remove_dir_all(&dir);
}

/// The write end of a pipe that nothing reads any more, so every write to it fails.
#[cfg(unix)]
fn closed_pipe() -> std::process::Stdio {
    let mut reader = Command::new("true")
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let pipe = reader.stdin.take().unwrap();
    reader.wait().unwrap();
    pipe.into()
}

/// The weight of a missing class gives a warning, so the tool writes to both outputs.
#[cfg(unix)]
#[test]
fn closed_outputs_keep_the_model() {
    let model_path = unique_tmp_dir("svm-train-closed").join("model");
    let status = Command::new(bin_path())
        .args(["-w777", "2"])
        .arg(data_file("heart_scale"))
        .arg(&model_path)
        .stdout(closed_pipe())
        .stderr(closed_pipe())
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(0));
    assert!(fs::read_to_string(model_path).unwrap().contains("total_sv"));
}

/// Cross-validation writes no file, so the printed result is all there is.
#[cfg(unix)]
#[test]
fn lost_cross_validation_result_is_an_error() {
    for svm_type in ["0", "3"] {
        let output = Command::new(bin_path())
            .args(["-q", "-v", "2", "-s", svm_type])
            .arg(data_file("heart_scale"))
            .stdout(closed_pipe())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.starts_with("can't write the cross-validation result: "),
            "{stderr}"
        );
    }
}
