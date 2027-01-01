# 37. Judge the returned point and add `stopping_report`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), [13](pr-13-budgets.md),
[28](pr-28-improvement-report.md) and [32](pr-32-scalar-metrics.md).

## Changes

See the section on [stopping criteria](#ep04-stopping). `get_solution_costs` and
everything that uses it get the argument `judged_point`. Add `stopping_report`.

## Files

`benchmarking/`, `visualization/profile_plot.py`, `visualization/convergence_plot.py`.

## Interface

```python
def stopping_report(
    results: BenchmarkResults,
    y_precision: float = 1e-4,
    cost_model: CostModel | str = "autodiff",
    max_cost: float | Callable | None = None,
    return_data: bool = False,
) -> pd.DataFrame: ...
```

## Background

- **OptiProfiler** has the same two ways of judging and calls them history-based and
  output-based. In the output-based one, the cost is the number of evaluations of the
  entire run, and a run that crashes never solves a problem.
- **The returned point** is `optimize_result.params`. Its function value is calculated
  directly after the optimization, like the other arrays in `BenchmarkResult`: without
  noise, and as merit value for problems with constraints. Do not use
  `optimize_result.fun`, which contains the noise.

## Be careful

- **Cost with `judged_point="returned"`:** the cost of the entire run if the returned
  point reaches the tolerance, otherwise infinite. If this cost is above `max_cost`, the
  problem is unsolved.
- **Runs that were ended at the budget** have no returned point. They count as unsolved,
  also if an evaluated point reached the tolerance. The same applies if the optimizer
  returned because its own limit for evaluations or iterations was reached. Such a run
  also has `end="budget"`, see [number 13](pr-13-budgets.md). An optimizer that never
  stops is useless for a user who waits for the result.
- **Runs with an error** count as unsolved.
- **Wrong kind of run:** `judged_point="returned"` raises an error if a result has
  `disable_convergence=True`. A plot or report that contains results with both values of
  `disable_convergence` shows a warning.
- **`stopping_report`:** "Solved", "Stopped too early" and "Did not stop" add up to one,
  together with the share of runs that raised an error. "Lost best point" is a part of
  "Stopped too early". "Extra cost" is the median over the problems that count as
  solved.
- **Repetitions and weights** are treated as in [number 32](pr-32-scalar-metrics.md).

## Done when

- All columns are tested on results written by hand, with one run of each kind: solved
  and stopped, stopped too early, ended at the budget, lost best point, error.
- With `judged_point="returned"`, the cost of a solved problem is never lower than with
  `"best_evaluated"`.
- The guide on [developing algorithms](pr-29-guide-on-developing-algorithms.md) gets a
  section on tuning convergence criteria. If the guide does not exist yet, number 29
  adds the section.
