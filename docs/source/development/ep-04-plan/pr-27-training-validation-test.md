# 27. Training, validation and test functions

**Needs:** [11](pr-11-benchmark-results.md) and
[21](pr-21-information-in-benchmark-function.md).

## Changes

Add `family` and `split` to `BenchmarkFunction` and `BenchmarkProblemInfo`, and the
argument `split` to `get_benchmark_problems` and `BenchmarkResults.subset`. Assign all
existing functions. The pull request starts with a list of families and their split for
review.

## Files

`benchmarking/benchmark_problem.py`, `benchmarking/more_wild.py`,
`benchmarking/cartis_roberts.py`, `benchmarking/get_benchmark_problems.py`, `.tools/`
for the script that draws the split.

## Done when

Tests check that all functions in optimagic have a split, that a family is never divided
and that the three parts of a set together are the complete set. A stored list makes
sure that the split of a function is not changed by accident.
