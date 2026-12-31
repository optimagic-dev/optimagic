# 30. First functions in Rust

**Needs:** [11](pr-11-benchmark-results.md),
[21](pr-21-information-in-benchmark-function.md) and [35](pr-35-optimize-options.md). It
consists of one pull request in optimagic-rust and one in optimagic. In between,
optimagic-rust is released for the first time.

## Changes

See the section on [Rust](#ep04-rust).

**In optimagic-rust:** Extend the scope in the README. Implement about ten functions
with their derivatives, including the slowest ones (`luksan15`, `luksan16`, `luksan17`
and `broydn_bd`) and all functions that use numba. Move `.tools/benchmark_references`
and the reference values from optimagic to this repository.

**In optimagic:** optimagic-rust becomes a required dependency. The classes of these
functions call the Rust functions, and their Python calculations are deleted. numba is
no longer used. Add `optimagic_rust_version` to `BenchmarkRunInfo`.

**Derivatives:** The existing functions have none in optimagic. Translate the closed
form derivatives from [#751](#ep04-plan-751) directly to Rust. There, they are tested
against numerical derivatives in `test_closed_form_derivatives.py`. Use the same tests.

## Files

A new module in optimagic-rust, `benchmarking/cartis_roberts.py`,
`benchmarking/more_wild.py`, `benchmarking/run_benchmark.py`, `pyproject.toml`.

## Be careful

- **Platforms:** Check first that packages of optimagic-rust can be built for all
  platforms and Python versions that optimagic supports, on PyPI and conda-forge. If one
  is missing, stop and discuss it, because optimagic can no longer be installed there.
- **Before a Python function is deleted**, compare it once with the Rust version at the
  start parameters, the solution and 100 random points. The result is part of the pull
  request, not of the tests.
- **Documentation:** The docstring of each class contains the formula and the source, so
  nobody has to read Rust to understand a problem.
- **Tests in optimagic** stay few: all problems can be evaluated, and the values at the
  start parameters and at the solution are correct. Everything else is tested in
  optimagic-rust.

## Done when

The functions agree with the stored reference values, residual by residual. The pull
request contains the time per evaluation in Python and Rust.
