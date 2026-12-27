// SPDX-License-Identifier: BSD-3-Clause
//! LIBSVM `svm-scale` command-line tool.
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

use libsvm_rs::io::{format_17g, format_g};
use libsvm_rs::util::MAX_FEATURE_INDEX;
use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::process;

/// Prints to standard output. C also ignores a failed write here.
fn say(text: fmt::Arguments<'_>) {
    let _ = io::stdout().write_fmt(text);
}

/// Prints to standard error. A failed write there must not stop the tool before it
/// writes the scaled data, so the error is ignored, as in C.
fn complain(text: fmt::Arguments<'_>) {
    let _ = io::stderr().write_fmt(text);
}

fn exit_with_help() -> ! {
    say(format_args!(
        "\
Usage: svm-scale [options] data_filename
options:
-l lower : x scaling lower limit (default -1)
-u upper : x scaling upper limit (default +1)
-y y_lower y_upper : y scaling limits (default: no y scaling)
-s save_filename : save scaling parameters to save_filename
-r restore_filename : restore scaling parameters from restore_filename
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

fn stop(why: &str) -> ! {
    complain(format_args!("{why}\n"));
    process::exit(1);
}

fn parse_feature_index(idx_str: &str) -> Result<i32, String> {
    let index = idx_str
        .parse::<i32>()
        .map_err(|_| format!("invalid feature index: {idx_str}"))?;
    if index <= 0 {
        return Err(format!(
            "feature index {index} out of valid range [1, {MAX_FEATURE_INDEX}]"
        ));
    }
    if index > MAX_FEATURE_INDEX {
        return Err(format!(
            "feature index {index} exceeds limit ({MAX_FEATURE_INDEX})"
        ));
    }
    Ok(index)
}

fn open_file_or_exit(filename: &str) -> File {
    File::open(filename).unwrap_or_else(|e| {
        complain(format_args!("can't open file {filename}: {e}\n"));
        process::exit(1);
    })
}

fn write_or_exit(result: io::Result<()>, filename: &str) {
    result.unwrap_or_else(|e| {
        complain(format_args!("can't write file {filename}: {e}\n"));
        process::exit(1);
    });
}

/// Stops on a failed write to standard output. A reader that closed the pipe,
/// such as `head`, ends the program without a message, as it does in C.
fn print_or_exit(result: io::Result<()>) {
    if let Err(e) = result {
        if e.kind() != io::ErrorKind::BrokenPipe {
            complain(format_args!("can't write the scaled data: {e}\n"));
        }
        process::exit(1);
    }
}

/// Parses `label index:value ...`. The error names the line.
///
/// A line that cannot be read in full must not reach the output: a dropped label
/// or a value replaced by zero gives scaled data that looks correct.
fn parse_line(
    line: io::Result<String>,
    line_num: usize,
    filename: &str,
) -> Result<(f64, Vec<(i32, f64)>), String> {
    let line = line.map_err(|e| format!("can't read file {filename}: {e}"))?;
    let mut parts = line.split_whitespace();
    let Some(target) = parts.next().and_then(|label| label.parse::<f64>().ok()) else {
        return Err(format!(
            "ERROR: failed to read labels: line {line_num} of {filename}"
        ));
    };
    let features = parts
        .map(|token| {
            let Some((index, value)) = token.split_once(':') else {
                return Err(format!(
                    "expected index:value at line {line_num} of {filename}, got: {token}"
                ));
            };
            let index = parse_feature_index(index)?;
            match value.parse::<f64>() {
                Ok(value) if value.is_finite() => Ok((index, value)),
                _ => Err(format!(
                    "invalid value at line {line_num} of {filename}: {token}"
                )),
            }
        })
        .collect::<Result<_, _>>()?;
    Ok((target, features))
}

/// Parses one row of a scaling parameter file, or exits.
fn parse_restore_row_or_exit<const N: usize>(line: Option<&str>, rfile: &str) -> [f64; N] {
    let numbers: Option<Vec<f64>> = line
        .unwrap_or_default()
        .split_whitespace()
        .map(|s| s.parse().ok())
        .collect();
    numbers
        .and_then(|numbers| numbers.try_into().ok())
        .unwrap_or_else(|| {
            complain(format_args!(
                "ERROR: failed to read scaling parameters: {rfile}\n"
            ));
            process::exit(1);
        })
}

fn warn_missing_scale_feature(index: i32, data_filename: &str, rfile: &str) {
    complain(format_args!(
        "WARNING: feature index {index} appeared in file {data_filename} was not seen in the scaling factor file {rfile}. The feature is scaled to 0.\n"
    ));
}

#[expect(
    clippy::cast_sign_loss,
    reason = "C converts the same signed feature index to a slice index"
)]
fn warn_unseen_feature_range(
    first: i32,
    last: i32,
    data_filename: &str,
    rfile: &str,
    feature_min: &mut [f64],
    feature_max: &mut [f64],
) {
    for j in first..=last {
        let ju = j as usize;
        #[expect(
            clippy::float_cmp,
            reason = "C warns only when the stored feature minimum and maximum differ"
        )]
        if ju < feature_min.len() && feature_min[ju] != feature_max[ju] {
            warn_missing_scale_feature(j, data_filename, rfile);
            feature_min[j as usize] = 0.0;
            feature_max[j as usize] = 0.0;
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Keep the command-line option parser in one place"
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "C converts the same signed feature index to a slice index"
)]
#[expect(
    clippy::if_not_else,
    reason = "Keep the C branch order for comparison with the original"
)]
fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut lower = -1.0_f64;
    let mut upper = 1.0_f64;
    let mut y_lower = 0.0_f64;
    let mut y_upper = 0.0_f64;
    let mut y_scaling = false;
    let mut save_filename: Option<String> = None;
    let mut restore_filename: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        if !args[i].starts_with('-') {
            break;
        }
        let flag = &args[i];
        i += 1;
        let value = parse_flag_arg(&args, &mut i);

        if flag.len() < 2 {
            complain(format_args!("unknown option\n"));
            exit_with_help();
        }
        match flag.as_bytes()[1] {
            b'l' => {
                lower = value.parse().unwrap_or_else(|_| exit_with_help());
            }
            b'u' => {
                upper = value.parse().unwrap_or_else(|_| exit_with_help());
            }
            b'y' => {
                y_lower = value.parse().unwrap_or_else(|_| exit_with_help());
                y_upper = parse_flag_arg(&args, &mut i)
                    .parse()
                    .unwrap_or_else(|_| exit_with_help());
                y_scaling = true;
            }
            b's' => {
                save_filename = Some(value.to_string());
            }
            b'r' => {
                restore_filename = Some(value.to_string());
            }
            _ => {
                complain(format_args!("unknown option\n"));
                exit_with_help();
            }
        }
    }

    if upper <= lower || (y_scaling && y_upper <= y_lower) {
        complain(format_args!("inconsistent lower/upper specification\n"));
        process::exit(1);
    }

    if restore_filename.is_some() && save_filename.is_some() {
        complain(format_args!("cannot use -r and -s simultaneously\n"));
        process::exit(1);
    }

    if i + 1 != args.len() {
        exit_with_help();
    }
    let data_filename = &args[i];

    // ── Pass 1: find max_index ───────────────────────────────────────
    let mut max_index: i32 = 0;
    let mut num_nonzeros: usize = 0;

    // If restoring, scan restore file for max_index first
    if let Some(ref rfile) = restore_filename {
        let f = File::open(rfile).unwrap_or_else(|_| {
            complain(format_args!("can't open file {rfile}\n"));
            process::exit(1);
        });
        let reader = BufReader::new(f);
        let mut lines = reader.lines();
        // Check for 'y' header
        if let Some(Ok(first_line)) = lines.next() {
            if first_line.starts_with('y') {
                // Skip y_lower y_upper and y_min y_max lines
                lines.next();
                lines.next();
            }
            // If first char is 'x', skip that line too; otherwise it was 'x' line
            if !first_line.starts_with('y') {
                // First line was the 'x' line, next is lower upper
                let _ = lines.next();
            } else {
                // Already consumed 'y' + 2 lines, need 'x' line + lower/upper line
                lines.next(); // 'x'
                lines.next(); // lower upper
            }
        }
        for line in lines.map_while(Result::ok) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if let Some(idx_str) = parts.first() {
                let idx = parse_feature_index(idx_str).unwrap_or_else(|why| stop(&why));
                max_index = max_index.max(idx);
            }
        }
    }

    // Scan data file for max_index and count nonzeros
    let f = open_file_or_exit(data_filename);
    let reader = BufReader::new(f);
    for (line_num, line) in (1..).zip(reader.lines()) {
        let (_, features) =
            parse_line(line, line_num, data_filename).unwrap_or_else(|why| stop(&why));
        for (idx, _) in features {
            max_index = max_index.max(idx);
            num_nonzeros += 1;
        }
    }

    // ── Pass 2: find min/max per feature ─────────────────────────────
    let n = (max_index + 1) as usize;
    let mut feature_max = vec![f64::NEG_INFINITY; n];
    let mut feature_min = vec![f64::INFINITY; n];
    let mut y_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;

    let f = open_file_or_exit(data_filename);
    let reader = BufReader::new(f);
    for (line_num, line) in (1..).zip(reader.lines()) {
        let (target, features) =
            parse_line(line, line_num, data_filename).unwrap_or_else(|why| stop(&why));
        y_max = y_max.max(target);
        y_min = y_min.min(target);

        let mut next_index = 1i32;
        for (idx, value) in features {
            // Implicit zeros for skipped indices
            for j in next_index..idx {
                let ju = j as usize;
                feature_max[ju] = feature_max[ju].max(0.0);
                feature_min[ju] = feature_min[ju].min(0.0);
            }

            let iu = idx as usize;
            feature_max[iu] = feature_max[iu].max(value);
            feature_min[iu] = feature_min[iu].min(value);
            next_index = idx + 1;
        }
        // Trailing implicit zeros
        for j in next_index..=max_index {
            let ju = j as usize;
            feature_max[ju] = feature_max[ju].max(0.0);
            feature_min[ju] = feature_min[ju].min(0.0);
        }
    }

    // ── Pass 2.5: save/restore ───────────────────────────────────────
    if let Some(ref rfile) = restore_filename {
        let content = std::fs::read_to_string(rfile).unwrap_or_else(|_| {
            complain(format_args!("can't open file {rfile}\n"));
            process::exit(1);
        });
        let mut lines = content.lines();

        let mut header = lines.next();
        if header.is_some_and(|line| line.starts_with('y')) {
            [y_lower, y_upper] = parse_restore_row_or_exit(lines.next(), rfile);
            [y_min, y_max] = parse_restore_row_or_exit(lines.next(), rfile);
            y_scaling = true;
            header = lines.next();
        }
        if !header.is_some_and(|line| line.starts_with('x')) {
            complain(format_args!(
                "ERROR: failed to read scaling parameters: {rfile}\n"
            ));
            process::exit(1);
        }
        [lower, upper] = parse_restore_row_or_exit(lines.next(), rfile);

        // Read per-feature min/max
        let mut next_restore_index = 1i32;
        for line in lines.filter(|line| !line.trim().is_empty()) {
            let (idx_str, bounds) = line
                .trim()
                .split_once(char::is_whitespace)
                .unwrap_or((line, ""));
            let idx = parse_feature_index(idx_str).unwrap_or_else(|why| stop(&why));
            let [fmin, fmax] = parse_restore_row_or_exit(Some(bounds), rfile);

            // Warn about features not seen in restore file
            warn_unseen_feature_range(
                next_restore_index,
                idx - 1,
                data_filename,
                rfile,
                &mut feature_min,
                &mut feature_max,
            );

            let iu = idx as usize;
            if iu < n {
                feature_min[iu] = fmin;
                feature_max[iu] = fmax;
            }
            next_restore_index = idx + 1;
        }
        // Remaining features
        warn_unseen_feature_range(
            next_restore_index,
            max_index,
            data_filename,
            rfile,
            &mut feature_min,
            &mut feature_max,
        );
    }

    if let Some(ref sfile) = save_filename {
        let mut out = File::create(sfile).unwrap_or_else(|_| {
            complain(format_args!("can't open file {sfile}\n"));
            process::exit(1);
        });
        if y_scaling {
            write_or_exit(writeln!(out, "y"), sfile);
            write_or_exit(
                writeln!(out, "{} {}", format_17g(y_lower), format_17g(y_upper)),
                sfile,
            );
            write_or_exit(
                writeln!(out, "{} {}", format_17g(y_min), format_17g(y_max)),
                sfile,
            );
        }
        write_or_exit(writeln!(out, "x"), sfile);
        write_or_exit(
            writeln!(out, "{} {}", format_17g(lower), format_17g(upper)),
            sfile,
        );
        for j in 1..=max_index {
            let ju = j as usize;
            #[expect(
                clippy::float_cmp,
                reason = "C writes a feature range only when the stored ends differ"
            )]
            if feature_min[ju] != feature_max[ju] {
                write_or_exit(
                    writeln!(
                        out,
                        "{} {} {}",
                        j,
                        format_17g(feature_min[ju]),
                        format_17g(feature_max[ju])
                    ),
                    sfile,
                );
            }
        }
    }

    // ── Pass 3: scale and output ─────────────────────────────────────
    let mut new_num_nonzeros: usize = 0;
    let mut out = BufWriter::new(io::stdout().lock());

    let f = open_file_or_exit(data_filename);
    let reader = BufReader::new(f);
    for (line_num, line) in (1..).zip(reader.lines()) {
        let (mut target, features) =
            parse_line(line, line_num, data_filename).unwrap_or_else(|why| {
                // `process::exit` does not flush the writer, and C keeps the rows it printed.
                print_or_exit(out.flush());
                stop(&why)
            });

        if y_scaling {
            #[expect(
                clippy::float_cmp,
                reason = "A label is compared with the minimum or maximum stored for it"
            )]
            if target == y_min {
                target = y_lower;
            } else if target == y_max {
                target = y_upper;
            } else {
                target = y_lower + (y_upper - y_lower) * (target - y_min) / (y_max - y_min);
            }
        }
        print_or_exit(write!(out, "{} ", format_17g(target)));

        let mut next_index = 1i32;
        let mut output = |index, value| {
            if let Some(scaled) =
                scale_feature(index, value, &feature_min, &feature_max, lower, upper)
            {
                print_or_exit(write!(out, "{index}:{} ", format_g(scaled)));
                new_num_nonzeros += 1;
            }
        };
        for (idx, value) in features {
            // Output implicit zeros for skipped features
            for j in next_index..idx {
                output(j, 0.0);
            }
            output(idx, value);
            next_index = idx + 1;
        }
        // Trailing features
        for j in next_index..=max_index {
            output(j, 0.0);
        }

        print_or_exit(writeln!(out));
    }
    print_or_exit(out.flush());

    if new_num_nonzeros > num_nonzeros {
        complain(format_args!(
            "WARNING: original #nonzeros {num_nonzeros}\n\
             \x20      > new      #nonzeros {new_num_nonzeros}\n\
             If feature values are non-negative and sparse, use -l 0 rather than the default -l -1\n"
        ));
    }
}

/// Returns the scaled value, or `None` when C writes nothing for the feature.
#[expect(
    clippy::cast_sign_loss,
    reason = "C converts the same signed feature index to a slice index"
)]
fn scale_feature(
    index: i32,
    value: f64,
    feature_min: &[f64],
    feature_max: &[f64],
    lower: f64,
    upper: f64,
) -> Option<f64> {
    let iu = index as usize;
    if iu >= feature_min.len() {
        return None;
    }

    // Skip single-valued features
    #[expect(
        clippy::float_cmp,
        reason = "C skips a feature when its stored minimum and maximum are equal"
    )]
    if feature_max[iu] == feature_min[iu] {
        return None;
    }

    #[expect(
        clippy::float_cmp,
        reason = "A scaled bound is compared with the value it was set to"
    )]
    let scaled = if value == feature_min[iu] {
        lower
    } else if value == feature_max[iu] {
        upper
    } else {
        lower + (upper - lower) * (value - feature_min[iu]) / (feature_max[iu] - feature_min[iu])
    };

    (scaled != 0.0).then_some(scaled)
}
