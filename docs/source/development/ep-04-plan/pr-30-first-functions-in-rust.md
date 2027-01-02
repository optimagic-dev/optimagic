# 30. First functions in Rust

**Needs:** [11](pr-11-benchmark-results.md),
[21](pr-21-information-in-benchmark-function.md) and [35](pr-35-optimize-options.md). It
consists of one pull request in optimagic-rust and one in optimagic. In between,
optimagic-rust is released for the first time.

## Changes

See the section on [Rust](#ep04-rust).

**In optimagic-rust:** Extend the scope in the README. Add the file with the copyright
notices from [number 21](pr-21-information-in-benchmark-function.md) to the repository
and the package, see the section on [licenses](#ep04-licenses). Implement the
calculations of about ten functions with their derivatives, including the slowest ones
(`luksan15`, `luksan16`, `luksan17` and `broydn_bd`) and all functions that use numba.
Each calculation is one Python function that takes and returns numbers and arrays, for
example `optimagic_rust.rosenbrock(x)`. Add the version of each calculation. Move
`.tools/benchmark_references` and the reference values from optimagic to this
repository.

**In optimagic:** optimagic-rust becomes a required dependency. The classes of these
functions stay in optimagic. Their methods call optimagic-rust, and their Python
calculations are deleted. numba is no longer used. Add `optimagic_rust_version` to
`BenchmarkRunInfo`.

**Derivatives:** The existing functions have none in optimagic. Translate the closed
form derivatives from [#751](#ep04-plan-751) directly to Rust. There, they are tested
against numerical derivatives in `test_closed_form_derivatives.py`. Use the same tests.

## Files

A new module in optimagic-rust, `benchmarking/cartis_roberts.py`,
`benchmarking/more_wild.py`, `benchmarking/run_benchmark.py`, `pyproject.toml`.

## Be careful

- **optimagic-rust only works with numbers and arrays.** It does not import optimagic
  and has no classes for functions, problems, bounds or constraints.
  `BenchmarkFunction`, `BenchmarkSolution`, marks, `family`, `split`, solutions, bounds
  and constraints stay in optimagic.
- **Versions:** optimagic-rust exports the version of each calculation as a dictionary
  from names to integers, `optimagic_rust.benchmark_versions`. The numbers are constants
  next to the calculations in Rust. The test from
  [number 21](pr-21-information-in-benchmark-function.md) moves to optimagic-rust. It
  fails if a function value changes and the version does not.
- **The class in optimagic keeps `version`** as the version it was written for.
  `get_benchmark_problems` compares it with `optimagic_rust.benchmark_versions` for the
  functions it returns. If they differ, it raises an error that names the function, both
  versions and the package that has to be updated. A test checks all functions.
- **Releases:** A correction of a calculation needs a release of optimagic-rust and then
  one of optimagic, with the new version and, if it changed, the new solution. optimagic
  requires a range of versions of optimagic-rust, so that a normal installation never
  runs into the error.
- **No automatic differentiation.** Derivatives are written by hand, and tests compare
  them with reference values or numerical derivatives. The [EP](#ep04-rust) explains
  why.
- **Conventions:** Follow the sections "Adding a new function" and "Design decisions" in
  the README of optimagic-rust.
- **Second derivatives:** Add `hess` for the functions of this pull request where
  [number 23](pr-23-general-benchmark-sets.md) asks for it, and test it against
  numerical derivatives of the gradient. `run_benchmark` only uses it after
  [#761](https://github.com/optimagic-dev/optimagic/pull/761).
- **Platforms:** Check first that packages of optimagic-rust can be built for all
  platforms and Python versions that optimagic supports, on PyPI and conda-forge. If one
  is missing, stop and discuss it, because optimagic can no longer be installed there.
- **Before a Python function is deleted**, compare it once with the Rust version at the
  start parameters, the solution and 100 random points. The result is part of the pull
  request, not of the tests.
- **Documentation:** The docstring of each class in optimagic contains the formula and
  the source, so nobody has to read Rust to understand a problem.
- **Tests in optimagic** stay few: all problems can be evaluated, and the values at the
  start parameters and at the solution are correct. Everything else is tested in
  optimagic-rust.

## Done when

The functions agree with the stored reference values, residual by residual. The pull
request contains the time per evaluation in Python and Rust.
