# 36. Multistart in benchmarks

**Needs:** [7](pr-07-complete-histories.md), [8](pr-08-create-optimize-result.md),
[10](pr-10-cost-models-in-history-plots.md), [11](pr-11-benchmark-results.md) and
[13](pr-13-budgets.md).

## Changes

See the section on [multistart](#ep04-multistart). `MultistartInfo` gets the field
`history` with all evaluations of a multistart optimization. `run_benchmark` judges it.
`criterion_plot` and `params_plot` use it instead of combining the local histories
themselves.

## Files

`optimization/multistart.py`, `optimization/optimize_result.py`,
`optimization/process_results.py`, `benchmarking/run_benchmark.py`,
`visualization/history_plots.py`.

## Background

- **Today:** `run_multistart_optimization` returns the result of the best local
  optimization and puts the others into `multistart_info`. `OptimizeResult.history` is
  therefore the history of one local optimization.
- **`criterion_plot`** builds a combined history itself, in
  `_get_stacked_local_histories` and `_prepend_exploration` in
  `visualization/history_plots.py`. It only has function values and parameters, no
  times, tasks or batches, so no costs can be calculated from it.
- **The exploration** is evaluated with `exploration_fun` and has the task
  `EvalTask.EXPLORATION`. Its values are stored sorted, not in the order of evaluation.

## Be careful

- **Order:** The combined history contains the exploration first and then the local
  optimizations in the order in which they were started.
- **Batches of the exploration:** The sample is evaluated in batches of
  `MultistartOptions.n_cores` points.
- **Batches of local optimizations:** Local optimizations that run at the same time
  share batch numbers. Batch `k` of each of them gets the same number in the combined
  history. The next group starts after the longest member of the previous one. With one
  core, each evaluation keeps its own batch.
- **Different prices in one batch:** A batch can now contain a function evaluation of
  one optimization and a derivative of another. Its cost is the highest price in the
  batch. Check that `History.get_costs` from [number 9](pr-09-cost-models.md) does this.
- **`n_free` and `solver_type`** are the same for all parts.
- **Budget and target** apply to the combined history. If `run_benchmark` ends a run
  during a local optimization, the evaluations of all local optimizations so far are
  kept.
- **`OptimizeResult.history` does not change.**
- **Stable file format:** The format of [number 16](pr-16-save-and-load-results.md) has
  to store the combined history, because it is the one that is judged. Whichever of the
  two pull requests is merged later adds it.
- **History plots:** For results in memory, `_get_stacked_local_histories` and
  `_prepend_exploration` in `visualization/history_plots.py` are replaced by the new
  history. Optimizations that are read from a log file keep using them until
  [EP-05](../ep-05-plan/plan.md) is implemented. The plots keep sorting the exploration
  from the worst to the best value, as today. Only the history is in the order of
  evaluation.

## Done when

- The combined history has as many entries as the exploration and all local
  optimizations together, and its lowest value is `res.fun`.
- In a benchmark with `scipy_lbfgsb` and multistart, the cost of solving a problem
  contains the exploration and all earlier local optimizations. A test checks this on a
  function with two local minima, where the first local optimization does not find the
  global one.
- With `n_cores=4`, a group of four local optimizations costs as much as its longest
  member.
- `criterion_plot` with `stack_multistart=True` and `params_plot` show the same values
  as before, with and without `show_exploration=True`, and work with every cost model.
