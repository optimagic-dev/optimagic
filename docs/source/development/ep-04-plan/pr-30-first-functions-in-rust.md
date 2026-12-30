# 30. First functions in Rust

**Needs:** [11](pr-11-benchmark-results.md) and
[21](pr-21-information-in-benchmark-function.md). It consists of one pull request in
optimagic-rust and one in optimagic. In between, optimagic-rust is released for the
first time.

## Changes

Extend the scope of optimagic-rust. Implement about ten functions with their
derivatives, including the slowest ones (`luksan15`, `luksan16`, `luksan17` and
`broydn_bd`). Add the argument `implementation` and the information in `run_info`, see
the section on [Rust](#ep04-rust).

## Files

A new module in optimagic-rust, `benchmarking/benchmark_problem.py`,
`benchmarking/get_benchmark_problems.py`, `benchmarking/run_benchmark.py`,
`pyproject.toml`.

## Done when

Tests compare both versions at the start parameters, the solution and random points. All
tests also pass without optimagic-rust. The pull request contains the time per
evaluation in Python and Rust.
