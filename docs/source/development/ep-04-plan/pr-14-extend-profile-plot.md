# 14. Extend `profile_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the values of `BenchmarkResult.end`.

## Changes

All changes in the section on [`profile_plot`](#ep04-profile-plot), and three changes
from other sections of the EP:

- The horizontal line for the share of problems that were solved by at least one
  optimizer, see [the best value](#ep04-best-value).
- The arguments `algorithm_subset` and `problem_subset`, as in `convergence_plot`.
- `palette` accepts a dictionary that maps optimizers to colors, in all plots.

Data profiles are [not added](#ep04-data-profiles). The documentation of `profile_plot`
says what replaces them and shows how to build one from `return_data=True`.

## Be careful

- **`max_cost` with `normalize_runtime=True`:** Set costs above `max_cost` to infinity
  first, then divide by the lowest cost of the problem. `max_cost` is not a limit of the
  x-axis of a performance profile. Without normalization, it is also the end of the
  x-axis.
- **The docstring names the deviations from the literature** that the EP lists in the
  goals of "Plots and reports": sloped lines, a linear x-axis, and no division by
  `n + 1`.

## Sketch from the prototype

The prototype that drew the example in the EP used the functions below. They are
inspiration, not a specification: names, data structures and the plotting code of the
implementation differ. `costs` is a Series with the cost of solving each problem for one
optimizer and one tolerance, infinite if it was not solved. `end` is the field `end` of
each run and `last_cost` the cost at its last evaluation.

```python
def profile_points(costs, max_cost):
    """Share of solved problems at every cost at which a problem is solved."""
    xs = np.unique(np.concatenate([[0.0], costs[np.isfinite(costs)], [max_cost]]))
    return xs, np.array([(costs <= x).mean() for x in xs])


def dashed_from(costs, end, last_cost):
    """Cost from which the share could be higher with a larger budget."""
    unfinished = ~np.isfinite(costs) & (end == "budget")
    return last_cost[unfinished].min() if unfinished.any() else np.inf


def solved_by_any(costs_of_all_optimizers):
    """Height of the horizontal line. Rows are problems, columns are optimizers."""
    return np.isfinite(costs_of_all_optimizers).any(axis=1).mean()
```

- The points are connected by straight lines (sloped lines). The solid part of a line
  ends at `dashed_from`, where the share is interpolated, and the dashed part starts
  there.
- In the example (`precision=[1e-3, 1e-7]`, `max_cost=8_000`), the lines of three
  optimizers become dashed at 4,000 and one at 5,291. These are the budgets
  `2000 * sqrt(n + 1)` of problems with three and six parameters.
- The horizontal line is drawn after the other lines and gets an entry in the legend.
  Behind the lines of the optimizers, it was not visible.

## Files

`visualization/profile_plot.py`, `visualization/backends.py`.

## Done when

The lines, including the point where they become dashed, are tested on a small example.
Plots work with all backends for one and several tolerances.
