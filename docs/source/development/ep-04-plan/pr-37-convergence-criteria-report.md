# 37. Judge the returned point and add `convergence_criteria_report`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), [13](pr-13-budgets.md),
[28](pr-28-improvement-report.md) and [32](pr-32-scalar-metrics.md).

## Changes

See the section on [convergence criteria](#ep04-convergence-criteria).
`get_solution_costs` and everything that uses it get the argument `judged_point`. Add
`convergence_criteria_report`.

## Files

`benchmarking/`, `visualization/profile_plot.py`, `visualization/convergence_plot.py`.

## Interface

```python
def convergence_criteria_report(
    results: BenchmarkResults,
    precision: float = 1e-4,
    cost_model: CostModel | str = "autodiff",
    max_cost: float | Callable | None = None,
    return_data: bool = False,
) -> pd.DataFrame: ...
```

## Background

- **OptiProfiler** has the same two ways of judging and calls them history-based and
  output-based. In the output-based one, the cost is the number of evaluations of the
  entire run, and a run that crashes never solves a problem.
- **The returned point** is `BenchmarkResult.params`. `run_benchmark` evaluates the
  function once at this point after the run, without noise, and stores the value and the
  violation of constraints in two new fields, `returned_fun` and `returned_violation`.
  They are `None` for runs that were ended. Do not use the function value that the
  optimizer reports, which contains the noise.

## Be careful

- **Words:** Convergence criteria are the tolerances with which an optimizer decides
  that a problem is solved. Stopping criteria are limits on evaluations, iterations or
  time. This report is about convergence criteria. "Ended too early" is not called
  "Converged too early", because an optimizer can also end a run for other reasons, for
  example a failed line search.
- **Cost with `judged_point="returned"`:** the cost of the entire run if the returned
  point reaches the tolerance, otherwise infinite. If this cost is above `max_cost`, the
  problem is unsolved.
- **Runs that were ended at the budget** have no returned point. They count as unsolved,
  also if an evaluated point reached the tolerance. The same applies if the optimizer
  returned because its own limit for evaluations or iterations was reached. Such a run
  also has `end="budget"`, see [number 13](pr-13-budgets.md). An optimizer that never
  ends a run by itself is useless for a user who waits for the result.
- **Runs with an error** count as unsolved.
- **Wrong kind of run:** `judged_point="returned"` raises an error if a result has
  `disable_convergence=True`. A plot or report that contains results with both values of
  `disable_convergence` shows a warning.
- **`convergence_criteria_report`:** "Solved", "Ended too early" and "Reached the
  budget" add up to one, together with the share of runs that raised an error. "Lost
  best point" is a part of "Ended too early". "Extra cost" is the median over the
  problems that count as solved.
- **Repetitions and weights** are treated as in [number 32](pr-32-scalar-metrics.md).

## Done when

- All columns are tested on results written by hand, with one run of each kind: solved,
  ended too early, ended at the budget, lost best point, error.
- With `judged_point="returned"`, the cost of a solved problem is never lower than with
  `"best_evaluated"`.
- The guide on [developing algorithms](pr-29-guide-on-developing-algorithms.md) gets a
  section on tuning convergence criteria. If the guide does not exist yet, number 29
  adds the section.
