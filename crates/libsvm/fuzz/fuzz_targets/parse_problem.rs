// SPDX-License-Identifier: BSD-3-Clause
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    let _ = libsvm_rs::io::load_problem_from_reader(Cursor::new(data));
});
