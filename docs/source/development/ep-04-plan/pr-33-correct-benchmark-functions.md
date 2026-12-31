# 33. Correct the benchmark functions

**Needs:** nothing.

## Changes

Correct the existing functions, start parameters and solutions, and the errors in how
benchmarks use them. Add the tests that compare all problems with their original
definition. Everything is taken from [#751](#ep04-plan-751), but is applied to the
existing functions and dictionaries. New classes follow in
[number 34](pr-34-classes-for-benchmark-problems.md), derivatives in
[number 30](pr-30-first-functions-in-rust.md).

**Errors in the functions:** 24 of the 60 problems in `"cartis_roberts"` differ from
their original definition. The description of #751 contains a table with each error and
the reason why the correction is right. Smaller corrections of start parameters, bounds
and solutions are listed below this table and in `CHANGES.md` of the branch.

**Errors in their use:**

- 22 Cartis-Roberts problems and `kowalik_osborne` are not marked as least-squares
  problems. `minimize` raises an error for them, and `run_benchmark` silently counts
  them as not solved.
- With `scaling=True`, `noise_free_fun` is evaluated at the scaled parameters without
  converting them back. For `rosenbrock_good_start`, the value at the start parameters
  is 9972 instead of 24.2. This makes results with noise and scaling wrong.

## Files

`benchmarking/cartis_roberts.py`, `benchmarking/more_wild.py`,
`benchmarking/get_benchmark_problems.py`, `.tools/benchmark_references/`,
`tests/optimagic/benchmarking/`.

From #751, `.tools/benchmark_references/`, the files in `reference_values/`,
`test_reference_values.py` and `test_solutions.py` can be used. The tests have to be
adapted to the dictionaries. `test_solutions.py` uses closed form derivatives for some
problems. Replace them by numerical ones, or leave these tests out until number 30.

## Be careful

- **Branches:** #751 changed the structure and the calculations of the functions in the
  same files. Do not cherry-pick commits. Transfer the formulas to the existing
  functions, one at a time, and let the reference values decide.
- **`functools.partial`** loses the mark of a function. Mark the result.
- **The reference script moves** to optimagic-rust in
  [number 30](pr-30-first-functions-in-rust.md). Do not integrate it deeply into
  optimagic.
- **Bounds:** The stored bounds are corrected but still not passed to optimizers. The
  [EP](#ep04-proposed-sets) decides that this stays so, which answers
  [#763](https://github.com/optimagic-dev/optimagic/issues/763). Say in the
  documentation of `"cartis_roberts"` that seven problems have bounds in CUTEst that are
  not used.
- [Number 1](pr-01-errors-in-benchmark-plots.md) changes the same files, but not the
  same errors.
- Results for the corrected problems are not comparable with earlier versions.
  `CHANGES.md` lists them.

## Done when

- All 114 problems agree with the reference values, residual by residual.
- All problems are marked as least-squares problems, and each one can be passed to
  `minimize`.
- `noise_free_fun` at the start parameters agrees with `start_criterion`, with and
  without scaling.
