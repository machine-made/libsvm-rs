# Full-precision parity drivers

Run `DIFF_SCOPE=full bash scripts/parity_ulp.sh` from the repository root.
The differential suite prepares the pinned upstream source and case manifest;
`build.sh` builds the C driver with both `-O0 -ffp-contract=off` and
`-O2 -ffp-contract=off`, and the Rust driver with `rustc -O`. It checks the
upstream commit and rejects changes to the three upstream source files used.

The drivers reuse the existing training argument parsers and replace only the
model output function. They read the freshly trained model in memory and call
`svm_predict_values` and `svm_predict_probability` (or their Rust counterparts)
on the training inputs. They do not reload a model rounded by the stock writer.
Every floating value uses `%.17g` or the driver's independent Rust equivalent; JSON tokens
without a decimal point or exponent receive `.0` to preserve signed zero.
Each model trains in a fresh process, preserving the reference RNG start state.

The seven arrays contain:

- `header_floats`: gamma, coef0, rho, probA, probB, probability density marks.
- `sv_coef`: coefficients, coefficient row first, then support vector.
- `support_vector_values`: feature values, support vector first, then node.
- `labels_counts`: SVM type, kernel, degree, class count, SV count, labels,
  per-class counts, then each sparse row's length and feature indices.
- `decision_values`: decision values for each input, then each class pair.
- `plain_predictions`: one prediction per input.
- `probabilities`: probability prediction label followed by class probabilities
  for each input. SVR returns only its prediction; its Laplace scale is in probA.

`run.py` requires every output class and rejects malformed/nonfinite captures.
Full runs record each included model and omitted suite case in
`reference/spread.json`; quick runs write `.tmp/parity_driver/spread-quick.json`
so they preserve the full-scope evidence.
Cross-validation accuracy remains a separate CLI suite check at `%g`; it is not
a full-precision prediction measurement. One-class probability training is not
in the existing suite's probability branch. No claim covers that branch.

The C optimization spread must be zero before the Rust comparison can pass.
`parity/tolerances.json` is the full-precision contract. The stock CLI suite's
historical warning tolerances do not relax this gate.

The driver does not use the library text formatter: the initial measurement
exposed integer trailing-zero loss there, now covered by a library regression
test. The driver tests round-trip bits,
including integer powers of ten, subnormals, and signed zero.
