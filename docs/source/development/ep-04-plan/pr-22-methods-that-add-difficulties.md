# 22. Methods that add difficulties

**Needs:** [21](pr-21-information-in-benchmark-function.md).

## Changes

Add `with_start_params`, `with_failures`, `with_rounding`, `with_bounds`,
`with_constraints` and `with_random_shift` to `BenchmarkProblem`. This includes issue
[#764](https://github.com/optimagic-dev/optimagic/issues/764).

## Files

`benchmarking/benchmark_problem.py`, `benchmarking/scaling.py`.

## Done when

All methods can be combined. Tests check that the known solution fulfills the added
bounds and constraints and has the correct function value.
