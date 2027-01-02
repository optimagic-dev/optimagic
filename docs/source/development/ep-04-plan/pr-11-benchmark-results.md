# 11. `BenchmarkResults`

**Needs:** [1](pr-01-errors-in-benchmark-plots.md), [7](pr-07-complete-histories.md),
[8](pr-08-create-optimize-result.md), [35](pr-35-optimize-options.md) and
[number 7 of EP-05](../ep-05-plan/pr-07-connect-loggers-and-histories.md).

## Changes

Add `BenchmarkResults`, `BenchmarkKey`, `BenchmarkProblemInfo` and `BenchmarkRunInfo`
with the methods `merge`, `subset`, `rename_optimizers` and `rename_problems`. Add
`BenchmarkResult`, which replaces the dictionary for a single result. `run_benchmark`
returns the new class. All plots and reports only need `results`. The argument
`problems` is deprecated. Unfinished results are kept. The argument `error_handling` of
`run_benchmark` is deprecated: the benchmark always goes on after an error. Until it is
removed, `"raise"` still ends the benchmark and both values show a `FutureWarning`.

## Files

`benchmarking/`, `optimization/optimize_options.py`, `visualization/profile_plot.py`,
`visualization/convergence_plot.py`.

## Be careful

- **Keep `BenchmarkResults` and `BenchmarkProblems` alike.** `BenchmarkProblems` comes
  from [number 34](pr-34-classes-for-benchmark-problems.md). `merge` uses its function
  that compares two problems. `rename_problems` changes the names in the keys and in
  `problems`, and raises an error if an old name does not exist or a new name is already
  used, like `BenchmarkProblems.rename`.
- `BenchmarkProblemInfo` also describes difficulties and attributes that are added later
  (`family`, `split`, `function_version`, `shift`, `start_violation`, `jumps`,
  `undefined_regions`). Each pull request that adds one of them extends the class.
- **Seeds:** `BenchmarkProblemInfo.seed` is `BenchmarkProblem.seed`.
  `BenchmarkResult.optimizer_seed` and `BenchmarkResult.noise_seed` are added in
  [number 17](pr-17-repetitions.md).
- **`BenchmarkRunInfo`** gets `max_cost`, `cost_model` and `target_precision` in
  [number 13](pr-13-budgets.md). Until then, it contains `max_evaluations`.
- **`end`** only has the values `"finished"` and `"error"` in this pull request.
  [Number 13](pr-13-budgets.md) adds `"target"` and `"budget"` and defines when each
  value is used.
- `merge` compares everything in `BenchmarkProblemInfo`. Compare numbers with a small
  tolerance, because rounding errors can differ between computers.
- **A result contains no `OptimizeResult`**, see the [EP](#ep04-results). Workers return
  the `BenchmarkResult` and not the `OptimizeResult`. `algorithm_output` contains
  objects of other libraries, and some of them cannot be sent to another process.
- **No parameters of evaluations:** Run every optimization with
  `logging=om.MemoryLogger(store_params=False)` from number 7 of EP-05. Do not collect
  parameters and remove them afterwards.
- **`noise_free_fun` and `constraint_violation`** are read from the `info` of each
  evaluation in the history. The functions of a `BenchmarkProblem` return them, see
  [number 34](pr-34-classes-for-benchmark-problems.md). Do not evaluate the function a
  second time. An evaluation that is only a derivative has no `info` and gets `NaN`.
- **`params`** is `OptimizeResult.params` as a flat array. For an unfinished result, it
  is the best evaluated point.
- **`message`** is `OptimizeResult.message`.

## Done when

Merging the results of two runs gives the same plots as one run. Conflicts between
problems or keys raise an error. An optimizer that fails after some evaluations has a
history. The old call with `problems` and `results` gives the same plots and shows a
`FutureWarning`, with positional and with keyword arguments.
