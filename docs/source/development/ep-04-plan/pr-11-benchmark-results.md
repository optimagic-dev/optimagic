# 11. `BenchmarkResults`

**Needs:** [1](pr-01-errors-in-benchmark-plots.md), [7](pr-07-complete-histories.md),
[8](pr-08-create-optimize-result.md) and [35](pr-35-optimize-options.md).

## Changes

Add `BenchmarkResults`, `BenchmarkKey`, `BenchmarkProblemInfo` and `BenchmarkRunInfo`
with the methods `merge`, `subset` and `rename_optimizers`. Add `BenchmarkResult`, which
replaces the dictionary for a single result. `run_benchmark` returns the new class. All
plots and reports only need `results`. The argument `problems` is deprecated. Unfinished
results are kept. The argument `error_handling` of `run_benchmark` is deprecated: the
benchmark always goes on after an error. Until it is removed, `"raise"` still stops the
benchmark and both values show a `FutureWarning`.

## Files

`benchmarking/`, `optimization/optimize_options.py`, `visualization/profile_plot.py`,
`visualization/convergence_plot.py`.

## Be careful

- `BenchmarkProblemInfo` also describes difficulties and attributes that are added later
  (`family`, `split`, `function_version`, `shift`, `start_violation`, `jumps`,
  `undefined_regions`). Each pull request that adds one of them extends the class.
- **`BenchmarkRunInfo`** gets `max_cost`, `cost_model` and `target_y_precision` in
  [number 13](pr-13-budgets.md). Until then, it contains `max_evaluations`.
- **`end`** only has the values `"stopped"` and `"error"` in this pull request.
  [Number 13](pr-13-budgets.md) adds `"target"` and `"budget"` and defines when each
  value is used.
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
