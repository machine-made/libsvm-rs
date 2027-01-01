// SPDX-License-Identifier: BSD-3-Clause
//! Check svm-scale command-line flags.

#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]
#![expect(clippy::indexing_slicing, reason = "Flag chunks are never empty")]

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
    Path::new(env!("CARGO_BIN_EXE_svm-scale-rs"))
}

#[test]
fn no_args_prints_help_and_exits_nonzero() {
    let output = Command::new(bin_path()).output().unwrap();
    assert!(!output.status.success());

    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Usage: svm-scale"));
}

#[test]
fn inconsistent_bounds_return_error() {
    let output = Command::new(bin_path())
        .arg("-l")
        .arg("1")
        .arg("-u")
        .arg("0")
        .arg(data_file("heart_scale"))
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("inconsistent lower/upper specification"));
}

#[test]
fn save_then_restore_produces_same_scaled_output() {
    let dir = unique_tmp_dir("svm-scale");
    let data_path = dir.join("tiny.scale");
    let scale_path = dir.join("tiny.params");

    fs::write(&data_path, "1 1:1.0 3:2.0\n-1 1:0.0 2:4.0 3:1.0\n1 2:2.0\n").unwrap();

    let out_save = Command::new(bin_path())
        .arg("-s")
        .arg(&scale_path)
        .arg(&data_path)
        .output()
        .unwrap();
    assert!(
        out_save.status.success(),
        "stderr: {}",
        String::from_utf8(out_save.stderr).unwrap()
    );
    assert!(scale_path.exists());

    let out_restore = Command::new(bin_path())
        .arg("-r")
        .arg(&scale_path)
        .arg(&data_path)
        .output()
        .unwrap();
    assert!(
        out_restore.status.success(),
        "stderr: {}",
        String::from_utf8(out_restore.stderr).unwrap()
    );

    let save_stdout = String::from_utf8(out_save.stdout).unwrap();
    let restore_stdout = String::from_utf8(out_restore.stdout).unwrap();
    assert_eq!(save_stdout, restore_stdout);
}

#[test]
fn sparse_scaling_matches_libsvm_reference_output_and_parameters() {
    // Expected output and parameter file come from vendor/libsvm/svm-scale.
    // The input exercises implicit zeroes, y scaling, and nondefault x bounds.
    let dir = unique_tmp_dir("svm-scale-reference");
    let data_path = dir.join("input.scale");
    let scale_path = dir.join("reference.params");
    fs::write(&data_path, "3 1:2 3:6\n-2 2:4 3:-2\n0 1:-1 2:8\n").unwrap();

    let output = Command::new(bin_path())
        .args(["-l", "-2", "-u", "3", "-y", "-1", "1", "-s"])
        .arg(&scale_path)
        .arg(&data_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "1 1:3 2:-2 3:3 \n-1 1:-0.333333 2:0.5 3:-2 \n-0.19999999999999996 1:-2 2:3 3:-0.75 \n"
    );
    assert_eq!(
        fs::read_to_string(&scale_path).unwrap(),
        "y\n-1 1\n-2 3\nx\n-2 3\n1 -1 2\n2 0 8\n3 -2 6\n"
    );

    let restored = Command::new(bin_path())
        .arg("-r")
        .arg(&scale_path)
        .arg(&data_path)
        .output()
        .unwrap();
    assert!(restored.status.success());
    assert_eq!(
        String::from_utf8(restored.stdout).unwrap(),
        "1 1:3 2:-2 3:3 \n-1 1:-0.333333 2:0.5 3:-2 \n-0.19999999999999996 1:-2 2:3 3:-0.75 \n"
    );
}

#[test]
fn scaling_emits_non_empty_output() {
    let output = Command::new(bin_path())
        .arg(data_file("heart_scale"))
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_ne!(stdout.trim(), "");
}

#[test]
fn negative_feature_index_returns_error_instead_of_panicking() {
    let dir = unique_tmp_dir("svm-scale-neg-index");
    let data_path = dir.join("negative_index.scale");
    fs::write(&data_path, "1 -1:0.5 1:1.0\n").unwrap();

    let output = Command::new(bin_path()).arg(&data_path).output().unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("feature index -1 out of valid range [1, 10000000]"),
        "stderr: {stderr}"
    );
}

#[test]
fn feature_index_limit_is_the_largest_index_that_works() {
    let dir = unique_tmp_dir("svm-scale-limit");
    fs::write(dir.join("last"), "1 10000000:1\n2 10000000:3\n").unwrap();
    let (stdout, _) = scale(&dir, &["last"]);
    assert_eq!(stdout, "1 10000000:-1 \n2 10000000:1 \n");

    let output = scale_text("svm-scale-over-limit", "1 10000001:1\n");
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("feature index 10000001 exceeds limit (10000000)"),
        "{stderr}"
    );
}

#[test]
fn y_scaling_requires_two_bounds() {
    let dir = unique_tmp_dir("svm-scale-bad-y");
    let data_path = dir.join("tiny.scale");
    fs::write(&data_path, "1 1:1.0\n").unwrap();

    let output = Command::new(bin_path())
        .arg("-y")
        .arg("0.0")
        .arg(&data_path)
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Usage: svm-scale"));
}

#[test]
fn scaling_with_mixed_flag_order_is_stable() {
    let dir = unique_tmp_dir("svm-scale-order");
    let output_path = dir.join("tiny.params");
    let data_path = dir.join("tiny.scale");
    fs::write(&data_path, "1 1:2.0 2:4.0\n-1 2:1.0\n").unwrap();

    let output = Command::new(bin_path())
        .arg("-u")
        .arg("1")
        .arg("-l")
        .arg("-1")
        .arg("-s")
        .arg(&output_path)
        .arg(&data_path)
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8(output.stderr).unwrap()
    );
    assert!(output_path.exists());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_ne!(stdout.trim(), "");
}

#[test]
fn scaling_accepts_permuted_scale_flags() {
    let dir = unique_tmp_dir("svm-scale-permuted-flags");
    let data_path = dir.join("tiny.scale");
    fs::write(&data_path, "1 1:2.0 2:4.0\n-1 2:1.0\n").unwrap();

    let orders: Vec<Vec<&str>> = vec![
        vec!["-u", "1", "-l", "-1", "-s"],
        vec!["-l", "-1", "-u", "1", "-s"],
        vec!["-s", "-u", "1", "-l", "-1"],
        vec!["-u", "1", "-s", "-l", "-1"],
    ];

    for (i, order) in orders.iter().enumerate() {
        let scale_path = dir.join(format!("tiny-{i}.params"));
        let mut command = Command::new(bin_path());
        for token in order {
            if *token == "-s" {
                command.arg(token).arg(&scale_path);
            } else {
                command.arg(token);
            }
        }
        let output = command.arg(&data_path).output().unwrap();

        assert!(
            output.status.success(),
            "order {:?} failed, stderr: {}",
            order,
            String::from_utf8(output.stderr).unwrap()
        );
        assert!(scale_path.exists());
    }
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
        stdout.contains("Usage: svm-scale"),
        "expected usage, got: {stdout}"
    );
}

#[test]
fn random_scale_flag_permutations_still_generate_output() {
    let dir = unique_tmp_dir("svm-scale-fuzz");
    let data_path = dir.join("tiny.scale");
    fs::write(&data_path, "1 1:2.0 2:4.0\n-1 2:1.0\n").unwrap();

    let base_chunks: Vec<Vec<&str>> = vec![vec!["-u", "1"], vec!["-l", "-1"], vec!["-s", ""]];

    let mut state = 0xC0FF_EE00_5A5A_1234u64;
    for i in 0..10 {
        let mut chunks = base_chunks.clone();
        shuffle_flag_chunks(&mut chunks[..], &mut state);

        let output_path = dir.join(format!("tiny-fuzz-{i}.params"));
        let mut command = Command::new(bin_path());
        for chunk in &chunks {
            if chunk[0] == "-s" {
                command.arg("-s").arg(&output_path);
            } else {
                command.args(chunk.iter().copied());
            }
        }
        let output = command.arg(&data_path).output().unwrap();

        assert!(
            output.status.success(),
            "iteration {i}, state {state}, stderr: {}",
            String::from_utf8(output.stderr).unwrap()
        );
        assert!(output_path.exists());
        assert_ne!(String::from_utf8(output.stdout).unwrap(), "");
    }
}

fn scale_text(tag: &str, text: &str) -> std::process::Output {
    let data_path = unique_tmp_dir(tag).join("input");
    fs::write(&data_path, text).unwrap();
    Command::new(bin_path()).arg(&data_path).output().unwrap()
}

#[test]
fn unreadable_lines_stop_the_program_and_write_no_data() {
    // Each input used to give scaled rows with a missing label or a value of zero.
    for (text, message) in [
        (
            "abc 1:1 2:3\n1 1:2 2:5\n",
            "failed to read labels: line 1 of",
        ),
        (
            "1 1:1 2:3\n\n1 1:2 2:5\n",
            "failed to read labels: line 2 of",
        ),
        ("1 1:2\n1 1:xx\n", "invalid value at line 2 of"),
        ("1 1:2\n1 1:1e999\n", "invalid value at line 2 of"),
        ("1 1:2\n1 1:3 4\n", "expected index:value at line 2 of"),
    ] {
        let output = scale_text("svm-scale-unreadable", text);
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!output.status.success(), "input: {text:?}");
        assert!(
            stderr.contains(message),
            "input: {text:?}, stderr: {stderr}"
        );
        assert!(output.stdout.is_empty(), "input: {text:?}");
    }
}

#[test]
fn damaged_parameter_file_stops_the_program() {
    let dir = unique_tmp_dir("svm-scale-damaged-parameters");
    let data_path = dir.join("input");
    let params = dir.join("params");
    fs::write(&data_path, "1 1:1 2:3\n0 1:2 2:5\n").unwrap();
    for text in [
        "",
        "x\n-1\n",
        "x\n-1 1\n1 0\n",
        "x\n-1 1\n1 0 zero\n",
        "y\n-1 1\n0 1\n",
    ] {
        fs::write(&params, text).unwrap();
        let output = Command::new(bin_path())
            .arg("-r")
            .arg(&params)
            .arg(&data_path)
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!output.status.success(), "parameters: {text:?}");
        assert!(
            stderr.contains("failed to read scaling parameters"),
            "stderr: {stderr}"
        );
        assert_eq!(output.stdout, b"");
    }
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
fn closed_output_pipe_does_not_panic() {
    let output = Command::new(bin_path())
        .arg(data_file("housing_scale"))
        .stdout(closed_pipe())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(String::from_utf8(output.stderr).unwrap(), "");
}

/// Runs the tool on a file that gives a new text each time the tool opens it.
/// `args` name the file as `changing`, and the tool must open it once for each text.
#[cfg(unix)]
fn scale_changing_file(dir: &Path, args: &[&str], texts: &[&'static str]) -> std::process::Output {
    use std::io::Write;
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let name = dir.join("changing");
    let pipes: Vec<_> = (0..texts.len())
        .map(|read| dir.join(format!("pipe{read}")))
        .collect();
    for pipe in &pipes {
        assert!(Command::new("mkfifo").arg(pipe).status().unwrap().success());
    }
    fs::rename(&pipes[0], &name).unwrap();
    let mut child = Command::new(bin_path())
        .args(args)
        .current_dir(dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A tool that stops early never opens the next pipe, and the thread then waits for ever.
    // Nothing joins the thread, so the test still ends.
    let texts = texts.to_vec();
    std::thread::spawn(move || {
        let mut later = pipes.iter().skip(1);
        for text in texts {
            // Opening waits for the tool, so the next pipe takes the name while this one is read.
            let mut writer = fs::OpenOptions::new().write(true).open(&name).unwrap();
            if let Some(next) = later.next() {
                fs::rename(next, &name).unwrap();
            }
            writer.write_all(text.as_bytes()).unwrap();
        }
    });
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(20) {
            // A killed tool has no exit code, so the check of the caller fails.
            child.kill().unwrap();
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    child.wait_with_output().unwrap()
}

/// C prints each row as it scales it, so an error in a later row keeps the rows before it.
/// The tool reads the data three times. A new pipe for each read gives each its own text, and
/// only the last one sees the damaged row.
#[cfg(unix)]
#[test]
fn rows_before_a_late_error_are_written() {
    let dir = unique_tmp_dir("svm-scale-late");
    let good = "1 1:1\n2 1:3\n";
    let output = scale_changing_file(&dir, &["changing"], &[good, good, "1 1:1\n2 1:x\n"]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("invalid value at line 2"), "{stderr}");
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "1 1:-1 \n");
    // Tools that copy the source tree stumble over a named pipe.
    fs::remove_dir_all(dir).unwrap();
}

/// The first read of the parameters sets the array size. Features that appear only in the
/// second read are outside the arrays, and the tool must ignore them.
#[cfg(unix)]
#[test]
fn features_added_between_two_reads_are_ignored() {
    let dir = unique_tmp_dir("svm-scale-grown");
    fs::write(dir.join("data"), "1 1:1\n2 1:4\n").unwrap();
    let output = scale_changing_file(
        &dir,
        &["-r", "changing", "data"],
        &["x\n-1 1\n1 0 4\n", "x\n-1 1\n1 0 4\n3 0 1\n2 0 1\n"],
    );
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(0), "{stderr}");
    assert_eq!(stderr, "");
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "1 1:-0.5 \n2 1:1 \n"
    );
    fs::remove_dir_all(dir).unwrap();
}

/// `/dev/full` fails every write, as a full disk does.
#[cfg(target_os = "linux")]
#[test]
fn unwritable_parameter_file_stops_the_program() {
    let dir = unique_tmp_dir("svm-scale-full");
    fs::write(dir.join("data"), "1 1:1\n2 1:3\n").unwrap();
    let output = Command::new(bin_path())
        .args(["-s", "/dev/full", "data"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("can't write file /dev/full"), "{stderr}");
    assert_eq!(output.stdout, b"");
}

fn scale(dir: &Path, args: &[&str]) -> (String, String) {
    let output = Command::new(bin_path())
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(output.status.success());
    (
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

/// The parameters skip features 2 and 4, and name feature 5, which the data does not have.
/// The expected text comes from C `svm-scale`.
#[test]
fn restore_warns_about_each_unknown_feature_as_c_does() {
    let dir = unique_tmp_dir("svm-scale-unknown");
    fs::write(dir.join("params"), "x\n-1 1\n1 0 4\n3 0 2\n5 0 1\n").unwrap();
    fs::write(dir.join("data"), "1 1:4 2:5 3:2 4:2\n2 1:2 2:3\n").unwrap();
    let (stdout, stderr) = scale(&dir, &["-r", "params", "data"]);
    assert_eq!(stdout, "1 1:1 3:1 5:-1 \n2 3:-1 5:-1 \n");
    assert_eq!(
        stderr,
        "WARNING: feature index 2 appeared in file data was not seen in the scaling factor file params. The feature is scaled to 0.\n\
         WARNING: feature index 4 appeared in file data was not seen in the scaling factor file params. The feature is scaled to 0.\n"
    );
}

/// The expected text comes from C `svm-scale`.
#[test]
fn more_nonzeros_give_the_counts_of_c() {
    let dir = unique_tmp_dir("svm-scale-nonzeros");
    fs::write(dir.join("data"), "1 1:1\n2 2:1\n3 1:3 2:4\n").unwrap();
    let (stdout, stderr) = scale(&dir, &["data"]);
    assert_eq!(stdout, "1 1:-0.333333 2:-1 \n2 1:-1 2:-0.5 \n3 1:1 2:1 \n");
    assert_eq!(
        stderr,
        "WARNING: original #nonzeros 4\n       > new      #nonzeros 6\n\
         If feature values are non-negative and sparse, use -l 0 rather than the default -l -1\n"
    );
    let (stdout, stderr) = scale(&dir, &["-l", "0", "data"]);
    assert_eq!(stdout, "1 1:0.333333 \n2 2:0.25 \n3 1:1 2:1 \n");
    assert_eq!(stderr, "");
}

/// The restore file does not name feature 2, which gives a warning.
#[cfg(unix)]
#[test]
fn closed_standard_error_keeps_the_scaled_data() {
    let dir = unique_tmp_dir("svm-scale-closed");
    fs::write(dir.join("params"), "x\n-1 1\n1 0 4\n").unwrap();
    fs::write(dir.join("data"), "1 1:4 2:5\n2 1:0 2:7\n").unwrap();
    let output = Command::new(bin_path())
        .args(["-r", "params", "data"])
        .current_dir(&dir)
        .stderr(closed_pipe())
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "1 1:1 \n2 1:-1 \n"
    );
}
