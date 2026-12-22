//! The message handler receives the progress text of C LIBSVM, and the library prints nothing.

#![expect(clippy::unwrap_used, reason = "Tests unwrap a known-valid result")]

use libsvm_rs::io::load_problem_from_reader;
use libsvm_rs::train::svm_train;
use libsvm_rs::{KernelType, Message, SvmParameterBuilder, set_message_handler, set_quiet};
use std::sync::Mutex;

static RECEIVED: Mutex<Vec<(bool, String)>> = Mutex::new(Vec::new());

fn record(message: Message<'_>) {
    let entry = match message {
        Message::Progress(text) => (false, text.to_owned()),
        Message::Warning(text) => (true, text.to_owned()),
    };
    RECEIVED.lock().unwrap().push(entry);
}

fn take(warnings: bool) -> String {
    let mut received = RECEIVED.lock().unwrap();
    let text = received
        .iter()
        .filter(|(is_warning, _)| *is_warning == warnings)
        .map(|(_, text)| text.as_str())
        .collect();
    received.clear();
    text
}

// One test, because the handler belongs to the whole process.
#[test]
fn handler_gets_the_c_text_until_it_is_silenced_or_removed() {
    let problem = load_problem_from_reader(&b"1 1:1\n-1 1:-1\n"[..]).unwrap();
    let param = SvmParameterBuilder::new()
        .kernel_type(KernelType::Linear)
        .c(1.0)
        .build()
        .unwrap();

    set_message_handler(Some(record));
    let _ = svm_train(&problem, &param);
    // C svm-train prints exactly this text for this problem.
    assert_eq!(
        take(false),
        "*\noptimization finished, #iter = 1\nnu = 0.500000\n\
         obj = -0.500000, rho = 0.000000\nnSV = 2, nBSV = 0\nTotal nSV = 2\n"
    );

    let mut weighted = param.clone();
    weighted.weight = vec![(7, 2.0)];
    let _ = svm_train(&problem, &weighted);
    assert_eq!(
        take(true),
        "WARNING: class label 7 specified in weight is not found\n"
    );

    set_quiet(true);
    let _ = svm_train(&problem, &weighted);
    assert_eq!(take(true), "");
    set_quiet(false);

    set_message_handler(None);
    let _ = svm_train(&problem, &weighted);
    assert_eq!(take(false), "");
}
