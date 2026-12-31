# 11. `BenchmarkResults`

**Needs:** [1](pr-01-errors-in-benchmark-plots.md), [7](pr-07-complete-histories.md),
[8](pr-08-create-optimize-result.md) and [35](pr-35-optimize-options.md).

## Changes

Add `BenchmarkResults`, `BenchmarkKey`, `BenchmarkProblemInfo` and `BenchmarkRunInfo`
with the methods `merge`, `subset` and `rename_optimizers`. Add `BenchmarkResult`, which
replaces the dictionary for a single result. `run_benchmark` returns the new class. All
plots and reports only need `results`. The argument `problems` is deprecated. Unfinished
results are kept. `OptimizeOptions` gets `error_handling`.

## Files

`benchmarking/`, `optimization/optimize_options.py`, `visualization/profile_plot.py`,
`visualization/convergence_plot.py`.

## Be careful

- `BenchmarkProblemInfo` also describes difficulties and attributes that are added later
  (`family`, `split`, `function_version`, `jumps`, `undefined_regions`). Each pull
  request that adds one of them extends the class.
- `merge` compares everything in `BenchmarkProblemInfo`. Compare numbers with a small
  tolerance, because rounding errors can differ between computers.
- `algorithm_output` contains objects of other libraries. Some of them cannot be
  pickled, so `run_benchmark` with several cores and saving results can fail because of
  them.

## Done when

Merging the results of two runs gives the same plots as one run. Conflicts between
problems or keys raise an error. An optimizer that fails after some evaluations has a
history. The old call with `problems` and `results` gives the same plots and shows a
`FutureWarning`, with positional and with keyword arguments.
