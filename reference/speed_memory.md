# Time and memory against C LIBSVM

Each number is the Rust result divided by the C result. Below `1.0`, Rust takes less.

| Problem | Training time | Prediction time, row by row | Prediction time, batch | Training memory | Prediction memory, batch |
|---|---:|---:|---:|---:|---:|
| dense, linear, 3 classes | 0.95 | 0.84 | 0.21 | 1.09 | 1.69 |
| dense, linear, 6 classes | 0.98 | 0.84 | 0.20 | 1.06 | 1.71 |
| dense, linear, 10 classes | 1.03 | 0.86 | 0.20 | 1.02 | 1.26 |
| dense, RBF, 3 classes | 0.90 | 0.84 | 0.40 | 1.01 | 1.28 |
| dense, RBF, 6 classes | 0.87 | 0.85 | 0.38 | 0.99 | 1.24 |
| dense, RBF, 10 classes | 0.88 | 0.89 | 0.37 | 0.96 | 1.26 |
| 80% filled, linear, 3 classes | 0.93 | 0.95 | 0.05 | 1.11 | 1.06 |
| 80% filled, linear, 10 classes | 1.04 | 0.95 | 0.06 | 0.91 | 1.25 |
| 80% filled, RBF, 3 classes | 0.92 | 0.97 | 0.17 | 0.99 | 1.04 |
| 80% filled, RBF, 10 classes | 0.92 | 0.97 | 0.17 | 0.89 | 1.05 |
| 5% filled, linear, 3 classes | 0.96 | 0.99 | 0.03 | 1.07 | 1.09 |
| 5% filled, linear, 10 classes | 0.99 | 0.99 | 0.03 | 0.99 | 1.08 |
| 5% filled, RBF, 3 classes | 0.98 | 1.02 | 0.28 | 0.99 | 1.08 |
| 5% filled, RBF, 10 classes | 0.99 | 1.01 | 0.28 | 1.00 | 0.95 |

## What was measured

- Date and machine: 2026-12-27, Linux, AMD Ryzen 9 9900X, rustc 1.101.0, g++ 16.2.1.
- C: the vendored LIBSVM 3.37, built with its own Makefile.
- Row by row: commit `5ff9300`. Batch and training: commit `4432285`, a state of the batch calls
  before their merge. The merged commit `4d0e212` differs from it only in the call for one row, where
  the compiler no longer inlines the kernel function.
- Data: random numbers around one centre per class. Dense problems have 16 features. The problems
  that are 80% filled have 20 features, and those that are 5% filled have 1,000.
- Runs: the median of 24 runs of the whole program, which include reading and writing the files.
  Each run was a new process on one fixed core, and the programs took turns.
- Memory: the median of the peak resident memory.
- Results: every program predicted with the model of the C tool. All model files and all
  predictions were the same, byte for byte.

## Limits

No other timing ran at the same time, but short bursts of background programs took up to a few cores.
The middle half of the runs of one program spread by up to 9% of its median. Read differences of
a few percent as no clear difference.

C is faster at training on two problems with ten classes and the linear kernel, by 3 to 4%. Row by
row, C is also up to 2% faster for the RBF kernel on data that is 5% filled. Prediction with Rust
needs more memory on 13 of the 14 problems, up to 1.7 times as much, because the tool holds the
whole test file. That is at most a few MiB here, and more for a larger file.

## Repeat it

```bash
bash scripts/speed_memory/run.sh . out 2 rowbyrow=5ff9300 batch=4d0e212
```

`out` is a new directory and `2` is the core. The run needs Linux, git, gcc, g++,
make, Rust and Python 3.11 or later.
