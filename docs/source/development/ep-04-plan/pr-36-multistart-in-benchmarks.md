# 36. Multistart in benchmarks

**Needs:** [7](pr-07-complete-histories.md), [8](pr-08-create-optimize-result.md),
[10](pr-10-cost-models-in-history-plots.md), [11](pr-11-benchmark-results.md),
[13](pr-13-budgets.md) and [number 8 of EP-05](../ep-05-plan/pr-08-multistart.md).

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

- **Records of EP-05:** After number 8 of EP-05, every part of a multistart optimization
  has its own records with a step number. Build the combined history from them. Do not
  combine the histories of the local results by hand.

- **Steps and groups:** The combined history stores two more numbers for each
  evaluation. `step` is 1 for the exploration and 2, 3, ... for the local optimizations,
  as in the records of [EP-05](#eeplogging). `group` is 0 for the exploration and 1, 2,
  ... for the groups of local optimizations. A history without multistart has step 0 and
  group 0 everywhere. Batch numbers count within a step.

- **Batches of the exploration:** The sample is evaluated in batches of
  `MultistartOptions.batch_size` points, which is `n_cores` by default. Today,
  `run_explorations` always uses `n_cores`.

- **Costs:** `History.get_costs` from [number 9](pr-09-cost-models.md) calculates them
  in three steps:

  1. The cost of each step on its own clock, from its own evaluations and batches, as
     for a history without multistart.
  1. The start of each group: the exploration starts at zero, the first group when the
     exploration ends, every other group when the longest member of the group before
     ends.
  1. The cost of an evaluation: the start of its group plus the cost on the clock of its
     step.

  With one core, a group has one member and the costs are the running total of all
  prices.

- **Costs are not sorted.** The members of a group overlap, so the cost of the combined
  history goes back at the start of every member. Everything that needs the best value
  up to a cost sorts the evaluations by cost first, with a stable sort. Check
  `get_solution_costs`, the convergence plots, `criterion_plot` and `params_plot`.

- **Do not share batch numbers between the members of a group.** An earlier version of
  this plan gave batch `k` of every member the same number and charged the highest price
  in it. This is only right if all evaluations of a member have the same price. If one
  member alternates between a function value (price 1) and a gradient (price 4) and
  another one does the opposite, three batches cost 9 instead of 6.

- **A group counts as simultaneous**, also if `batch_size` is larger than `n_cores`.
  `History.add_batch` counts evaluations in the same way: by `batch_size`, not by the
  number of workers.

- **`n_free` and `solver_type`** are the same for all parts.

- **How `run_benchmark` runs a group:** The members run one after the other in the
  process of the run, with `batch_evaluator="sequential"` from
  [number 39](pr-39-sequential-batch-evaluator.md) for the batch evaluator of multistart
  as well. Starting workers would take longer than the optimizations.

- **Budget and target** use the clock of the whole optimization, with the mechanism of
  [number 13](pr-13-budgets.md). Each member gets the start of its group as offset.

  - A member is ended when the offset plus its own cost reaches the budget. The other
    members of the group still run, because they would have run at the same time.
  - If a member reaches the target at cost `t`, later members of the same group are
    ended when their clock reaches `t`. What they would do afterwards cannot change the
    result.
  - No group is started after the budget or the target was reached.
  - The evaluations of all local optimizations so far are kept, also of those that were
    ended.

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
  member. A test on histories written by hand has two members with different prices per
  evaluation (1, 4, 1 and 4, 1, 1): the group costs 6.
- The example of the EP is a test: exploration of 100 points on four cores, members with
  costs of 80, 120, 60 and 200. The 50th evaluation of the second member has a cost of
  75, and the second group starts at 225.
- In a benchmark with parallel multistart, a run that reaches the target in the second
  member of a group has the same cost of solving the problem as the same run without a
  target.
- `criterion_plot` with `stack_multistart=True` and `params_plot` show the same values
  as before, with and without `show_exploration=True`, and work with every cost model.
