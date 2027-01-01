# 19. Add `accuracy_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for `target_precision`.

## Changes

Add the plot and remove `deviation_plot`.

## Files

One new file in `visualization/`, `visualization/deviation_plot.py`.

## Background

The example in the EP was drawn with a prototype:

- **Relation to profiles:** The share at `d` digits is the share of problems that are
  solved with a tolerance of `10 ** -d` within `max_cost`. This can be tested against
  `get_solution_costs`.
- **Lines:** The share is calculated at every number of digits that occurs, and the
  points are connected by straight lines, like the sloped lines in `profile_plot`. The
  maintainer asked for this on 2027-01-01, because the correct steps are harder to
  compare by eye. `line_shape="steps"` draws the steps, as in `profile_plot`.
- **Example:** The figure in the EP uses `max_cost=100`. At the default budget, all
  lines were between 87 and 100 percent and hard to tell apart.
- **Axis:** The x-axis ends at the `target_precision` of the results, which is seven
  digits by default. `run_benchmark` ends runs there, see [number 13](pr-13-budgets.md),
  so more digits are not informative. Without a target, the axis ends at ten digits.
  Problems that were solved exactly are counted at every number of digits.

## Sketch from the prototype

The prototype is inspiration, not a specification. `missing` contains, for one optimizer
and each problem, the share of the improvement that is missing at the last evaluation
within `max_cost`. `limit` is the end of the axis.

```python
def accuracy_points(missing, limit):
    """Share of problems with at least d correct digits, at every d that occurs."""
    with np.errstate(divide="ignore"):
        digits = np.clip(-np.log10(missing.to_numpy()), 0, limit)
    points = np.unique(np.concatenate([[0.0], digits, [limit]]))
    return points, np.array([(digits >= d).mean() for d in points])
```

## Absolute errors

`normalize_distance=True` is the default and gives the plot of the EP. With `False`:

- The x-axis is the negative logarithm (base 10) of `fun(x) - fun(best)`, or of the
  difference of the merit values for problems with bounds or constraints. The argument
  has the name and meaning that it has in `convergence_plot`.
- The best value follows the [rules for the best value](#ep04-best-value).
- The axis has no natural end. It ends at the largest finite number of digits in the
  data, and runs with an error of exactly zero count at every number of digits.
- If runs ended at their target, show a `UserWarning` that says how many and recommends
  `target_precision=None`. These runs count with the accuracy that they reached.
- Nothing else gets an absolute tolerance. The maintainer decided on 2027-01-01 that
  this is an option for showing errors in these two plots, not for what counts as
  solved.

## Done when

As for [number 18](pr-18-solution-cost-plot.md). In addition, there is a test for a
problem that was solved exactly, because the number of correct digits is then infinite,
and tests for `line_shape="steps"` and `normalize_distance=False`, including the
warning.
