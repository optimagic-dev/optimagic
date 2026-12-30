# 25. Documentation on comparing optimizers

**Needs:** [14](pr-14-extend-profile-plot.md) to
[20](pr-20-benchmark-summary-and-comparison-plot.md). Benchmark sets are added when they
are finished.

## Changes

Rewrite the how-to guide, and add the background page and the list of benchmark sets, as
described in the section on [documentation](#ep04-documentation).

## Files

`docs/source/how_to/how_to_benchmarking.ipynb`,
`docs/source/explanation/benchmarking.md`, `docs/source/reference/benchmark_sets.md`.

## Examples

These should be part of the guide:

- **Measured prices for a single problem.** A user has a closed form derivative that is
  much cheaper than automatic differentiation. They measure the durations of the
  function and the derivative once and write a cost model that returns them, see
  [number 9](pr-09-cost-models.md). `criterion_plot` then shows how long an optimization
  takes, with the same prices for all optimizers.
- **Optimizers with different numbers of cores**, see the example in
  [number 12](pr-12-judging-results-and-cost-models.md). It explains why parallel
  optimizers have to run once for each number of cores.
- **A parallel optimizer and L-BFGS-B with parallel numerical derivatives.** The number
  of cores has to be the same in the options of the parallel optimizer and in the
  [custom cost model](#ep04-custom-prices). There is no warning if they differ.

## Done when

All points for comparing optimizers are covered and the guide contains one complete
example with a written conclusion. The list of sets is created from the code, and a test
checks that each set has a description. The documentation builds without errors.
