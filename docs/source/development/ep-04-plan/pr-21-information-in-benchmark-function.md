# 21. Information in `BenchmarkFunction`

**Needs:** nothing.

## Changes

Add the methods and attributes from the [table in the EP](#ep04-benchmark-function),
`create_problem`, `create_random_problems` and the argument `n_start_points`. Fill in
the information for the Moré-Wild and Cartis-Roberts functions. Add a file with the
copyright notices of CUTEst and BenDFO, see the section on
[licenses](#ep04-existing-projects).

## Files

`benchmarking/benchmark_problem.py`, `benchmarking/more_wild.py`,
`benchmarking/cartis_roberts.py`, `benchmarking/get_benchmark_problems.py`.

## Done when

Tests check for all functions that they can be evaluated in the whole start region and
that known solutions are inside the search region. The existing sets do not change.
