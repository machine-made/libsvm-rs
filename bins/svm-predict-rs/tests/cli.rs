// SPDX-License-Identifier: BSD-3-Clause
//! Check svm-predict command-line flags.

#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "../../../tests/cli_flag_helpers.rs"]
mod cli_flag_helpers;

use cli_flag_helpers::shuffle_flag_chunks;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

/// A fresh copy of a file in `data`, so that a faulty tool can't damage the input of other tests.
fn data_file(name: &str) -> PathBuf {
    let copy = unique_tmp_dir("data").join(name);
    fs::copy(workspace_root().join("data").join(name), &copy).unwrap();
    copy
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
    Path::new(env!("CARGO_BIN_EXE_svm-predict-rs"))
}

#[test]
fn no_args_prints_help_and_exits_nonzero() {
    let output = Command::new(bin_path()).output().unwrap();
    assert!(!output.status.success());

    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Usage: svm-predict"));
}

#[test]
fn prediction_writes_output_file() {
    let dir = unique_tmp_dir("svm-predict");
    let output_path = dir.join("predictions.txt");

    let output = Command::new(bin_path())
        .arg("-q")
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    assert!(output_path.exists());

    let lines = fs::read_to_string(&output_path).unwrap();
    assert_eq!(lines.lines().count(), 270);
}

/// The tool predicts and writes 4,096 rows at a time.
#[test]
fn a_file_longer_than_one_part_gives_every_row_in_order() {
    let dir = unique_tmp_dir("svm-predict-parts");
    let predict = |test: &Path, name: &str| {
        let output_path = dir.join(name);
        let output = Command::new(bin_path())
            .arg(test)
            .arg(data_file("heart_scale.model"))
            .arg(&output_path)
            .output()
            .unwrap();
        assert!(output.status.success());
        let summary = String::from_utf8(output.stdout).unwrap();
        (fs::read_to_string(&output_path).unwrap(), summary)
    };
    let rows = fs::read_to_string(data_file("heart_scale")).unwrap();
    let long = dir.join("long.txt");
    fs::write(&long, rows.repeat(16)).unwrap();

    let (labels, summary) = predict(&data_file("heart_scale"), "short.out");
    let (all_labels, long_summary) = predict(&long, "long.out");
    assert_eq!(all_labels.lines().count(), 4320);
    assert_eq!(all_labels, labels.repeat(16));
    let percent = |text: &str| text.split_once('%').unwrap().0.to_owned();
    assert_eq!(percent(&long_summary), percent(&summary));
    assert!(long_summary.contains("/4320)"));
}

const PROBABILITY_MODEL: &str = "svm_type c_svc\nkernel_type linear\nnr_class 2\ntotal_sv 2\nrho 0.25\nlabel 1 -1\nprobA -1.5\nprobB 0.125\nnr_sv 1 1\nSV\n1 1:1 \n-1 2:1 \n";

/// The tool predicts 4,096 rows at a time, so these files end before, at and after a part.
#[test]
fn probability_output_has_one_header_for_all_parts() {
    let dir = unique_tmp_dir("svm-predict-prob-parts");
    let (data, model, predictions) = (dir.join("data"), dir.join("model"), dir.join("out"));
    fs::write(&model, PROBABILITY_MODEL).unwrap();
    let rows = ["1 1:0.5 2:-1\n", "-1 1:-2 2:0.75\n", "1 2:3\n"];
    let predict = |count: usize| {
        let text: String = rows.iter().copied().cycle().take(count).collect();
        fs::write(&data, text).unwrap();
        let output = Command::new(bin_path())
            .args(["-b", "1", "-q"])
            .args([&data, &model, &predictions])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        fs::read_to_string(&predictions).unwrap()
    };
    // The text comes from vendor/libsvm/svm-predict, and the tool promises exactly this text.
    let short = predict(3);
    assert_eq!(
        short,
        "labels 1 -1\n1 0.851953 0.148047\n-1 0.00970848 0.990292\n-1 0.00669285 0.993307\n"
    );
    let (header, results) = short.split_once('\n').unwrap();
    for count in [4095, 4096, 4097] {
        let expected: Vec<&str> = std::iter::once(header)
            .chain(results.lines().cycle().take(count))
            .collect();
        assert!(predict(count).lines().eq(expected), "{count} rows");
    }
}

/// The reader takes the first part and closes. The rest does not fit into the pipe.
#[cfg(unix)]
#[test]
fn a_write_error_after_the_first_part_is_an_error() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::mpsc::{RecvTimeoutError, channel};
    use std::time::Duration;

    let dir = unique_tmp_dir("svm-predict-late-error");
    let (data, model, pipe) = (dir.join("data"), dir.join("model"), dir.join("pipe"));
    fs::write(&model, PROBABILITY_MODEL).unwrap();
    fs::write(&data, "1 1:0.5 2:-1\n".repeat(100_000)).unwrap();
    assert!(
        Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap()
            .success()
    );
    let mut tool = Command::new(bin_path())
        .args([&data, &model, &pipe])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Opening the pipe waits for the tool. A tool that stops before that must not stop the test.
    let (sender, lines) = channel();
    let reader_end = pipe.clone();
    std::thread::spawn(move || {
        let reader = BufReader::new(fs::File::open(reader_end).unwrap());
        let count = reader.lines().take(5000).map_while(Result::ok).count();
        sender.send(count).unwrap();
    });
    let mut count = Err(RecvTimeoutError::Timeout);
    for _ in 0..20 {
        let ended = tool.try_wait().unwrap().is_some();
        // After the tool ends, its reader still has this second for the last lines.
        count = lines.recv_timeout(Duration::from_secs(1));
        if count.is_ok() || ended {
            break;
        }
    }
    if count.is_err() {
        // The tool has ended already, or it hangs.
        tool.kill().unwrap();
    }
    fs::remove_file(&pipe).unwrap();

    let output = tool.wait_with_output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(count, Ok(5000), "{stderr}");
    assert!(stderr.contains("pipe"), "{stderr}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("Accuracy"), "{stdout}");
}

#[test]
fn probability_flag_rejected_for_non_probability_model() {
    let dir = unique_tmp_dir("svm-predict-prob");
    let output_path = dir.join("predictions.txt");

    let output = Command::new(bin_path())
        .arg("-b")
        .arg("1")
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Model does not support probability estimates"));
}

#[test]
fn regression_probability_text_matches_libsvm() {
    // The text and the predictions come from vendor/libsvm/svm-predict. The comparison is
    // exact (zero tolerance), because the tool promises the text of C.
    let dir = unique_tmp_dir("svm-predict-svr-prob");
    let (data, model, predictions) = (dir.join("data"), dir.join("model"), dir.join("out"));
    fs::write(&data, "1 1:1\n-1 2:1\n0.5 1:2 2:1\n").unwrap();
    fs::write(&model, "svm_type epsilon_svr\nkernel_type linear\nnr_class 2\ntotal_sv 2\nrho 0.5\nprobA 0.25\nSV\n1 1:1 \n-0.5 2:2 \n").unwrap();
    let predict = |options: &[&str]| {
        let output = Command::new(bin_path())
            .args(options)
            .args([&data, &model, &predictions])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            fs::read_to_string(&predictions).unwrap(),
            "0.5\n-1.5\n0.5\n"
        );
        // The next call must write its own file.
        fs::remove_file(&predictions).unwrap();
        String::from_utf8(output.stdout).unwrap()
    };
    assert_eq!(
        predict(&["-b", "1"]),
        "Prob. model for test data: target value = predicted value + z,\nz: Laplace distribution e^(-|z|/sigma)/(2sigma),sigma=0.25\nMean squared error = 0.166667 (regression)\nSquared correlation coefficient = 0.942308 (regression)\n"
    );
    assert_eq!(predict(&["-b", "1", "-q"]), "");
}

#[test]
fn mixed_flag_order_preserves_quiet_prediction() {
    let dir = unique_tmp_dir("svm-predict-order");
    let output_path = dir.join("predictions.txt");

    let output = Command::new(bin_path())
        .arg("-b")
        .arg("0")
        .arg("-q")
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stderr.contains("Accuracy ="));
    assert!(output_path.exists());
}

#[test]
fn quiet_flag_variants_with_probability_off() {
    let dir = unique_tmp_dir("svm-predict-permutations");
    let args = vec![vec!["-b", "0", "-q"], vec!["-q", "-b", "0"], vec!["-q"]];

    for flag_order in args {
        let output_path = dir.join(format!("predictions-{}.txt", flag_order.join("-")));
        let mut command = Command::new(bin_path());
        for flag in &flag_order {
            command.arg(flag);
        }
        let output = command
            .arg(data_file("heart_scale"))
            .arg(data_file("heart_scale.model"))
            .arg(&output_path)
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "args {:?} failed, stderr: {}",
            flag_order,
            String::from_utf8(output.stderr).unwrap()
        );
        assert!(output_path.exists());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!stderr.contains("Accuracy ="));
    }
}

#[test]
fn quiet_mode_suppresses_accuracy_summary() {
    let dir = unique_tmp_dir("svm-predict-quiet");
    let output_path = dir.join("predictions.txt");

    let output = Command::new(bin_path())
        .arg("-q")
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .output()
        .unwrap();

    assert!(output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stderr.contains("Accuracy ="));
}

#[test]
fn probability_flag_without_value_prints_help() {
    let dir = unique_tmp_dir("svm-predict-bad-flag");
    let output_path = dir.join("predictions.txt");

    let output = Command::new(bin_path())
        .arg("-b")
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Usage: svm-predict"));
}

#[test]
fn bare_dash_prints_help_and_does_not_panic() {
    // A lone "-" has no flag letter; must not panic (was: as_bytes()[1] OOB).
    let output = Command::new(bin_path())
        .arg("-")
        .arg("a")
        .arg("b")
        .arg("c")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout.contains("Usage: svm-predict"),
        "expected usage, got: {stdout}"
    );
}

#[test]
fn random_flag_chunk_permutations_preserve_quiet_behavior() {
    let dir = unique_tmp_dir("svm-predict-fuzz");
    let mut state = 0x5A5A_5A5A_DEAD_BEEFu64;
    let base_chunks: Vec<Vec<&str>> = vec![vec!["-b", "0"], vec!["-q"]];

    for i in 0..12 {
        let mut chunks = base_chunks.clone();
        shuffle_flag_chunks(&mut chunks[..], &mut state);

        let output_path = dir.join(format!("predictions-{i}.txt"));
        let mut command = Command::new(bin_path());
        for chunk in &chunks {
            command.args(chunk.iter().copied());
        }
        let output = command
            .arg(data_file("heart_scale"))
            .arg(data_file("heart_scale.model"))
            .arg(&output_path)
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();

        assert!(
            output.status.success(),
            "iteration {i}, seed state {state}, stderr: {stderr}"
        );
        assert!(output_path.exists());
        assert!(stderr.is_empty() || !stderr.contains("Accuracy ="));
    }
}

#[test]
fn accuracy_goes_to_standard_output_as_in_c() {
    let output_path = unique_tmp_dir("svm-predict-stdout").join("predictions.txt");
    let output = Command::new(bin_path())
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "Accuracy = 86.6667% (234/270) (classification)\n"
    );
    assert_eq!(output.stderr, b"");
}

#[test]
fn one_class_probability_header_matches_c() {
    let dir = unique_tmp_dir("svm-predict-one-class");
    let model = dir.join("model");
    let output_path = dir.join("predictions.txt");
    let marks = ["0.5"; 10].join(" ");
    fs::write(
        &model,
        format!(
            "svm_type one_class\nkernel_type linear\nnr_class 2\ntotal_sv 1\nrho 0\n\
             prob_density_marks {marks}\nSV\n1 1:1 \n"
        ),
    )
    .unwrap();
    let output = Command::new(bin_path())
        .args(["-b", "1"])
        .arg(data_file("heart_scale"))
        .arg(&model)
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = fs::read_to_string(&output_path).unwrap();
    assert_eq!(text.lines().next(), Some("label normal outlier"));
}

#[cfg(target_os = "linux")]
#[test]
fn full_disk_is_reported() {
    let output = Command::new(bin_path())
        .arg("-q")
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg("/dev/full")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("can't write output file"),
        "stderr: {stderr}"
    );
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

#[cfg(unix)]
#[test]
fn closed_standard_output_keeps_the_predictions() {
    let output_path = unique_tmp_dir("svm-predict-closed").join("predictions.txt");
    let output = Command::new(bin_path())
        .arg(data_file("heart_scale"))
        .arg(data_file("heart_scale.model"))
        .arg(&output_path)
        .stdout(closed_pipe())
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stderr).unwrap(), "");
    assert_eq!(
        fs::read_to_string(output_path).unwrap().lines().count(),
        270
    );
}

#[test]
fn unused_probability_support_gives_a_notice_unless_quiet() {
    let dir = unique_tmp_dir("svm-predict-notice");
    let model = "svm_type c_svc\nkernel_type linear\nnr_class 2\ntotal_sv 2\nrho 0\nlabel 1 -1\n\
                 probA -1\nprobB 0\nnr_sv 1 1\nSV\n0.5 1:1 \n-0.5 1:-1 \n";
    fs::write(dir.join("model"), model).unwrap();
    fs::write(dir.join("data"), "1 1:1\n-1 1:-1\n").unwrap();
    for (flags, expected) in [
        (
            &[][..],
            "Model supports probability estimates, but disabled in prediction.\n\
             Accuracy = 100% (2/2) (classification)\n",
        ),
        (&["-q"][..], ""),
    ] {
        let output = Command::new(bin_path())
            .args(flags)
            .args(["data", "model", "predictions"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
    }
}

#[cfg(unix)]
#[test]
fn closed_standard_error_keeps_the_exit_status() {
    let status = Command::new(bin_path())
        .args(["no-data", "no-model", "no-output"])
        .stderr(closed_pipe())
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(1));
}
