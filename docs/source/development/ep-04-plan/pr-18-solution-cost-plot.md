# 18. Add `solution_cost_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

## Changes

Add `solution_cost_plot` as described in the section "Plots and reports" of the
[EP](../ep-04-benchmarking.md).

## Files

One new file in `visualization/`, `visualization/backends.py`.

## Background

The example in the EP was drawn with a prototype. It made the following choices, which
the EP does not decide:

- **Layout:** Problems are rows and optimizers are columns. The maintainer decided this
  on 2027-01-01, so that the names of problems are horizontal and the figure grows
  downwards. The first version of the prototype had problems as columns.
- **Order:** Problems are sorted by the number of optimizers that solved them, then by
  the average logarithm of the cost. The easiest problem is at the top.
- **Size:** The prototype used 16 pixels per row plus the margins, which are about 1,000
  pixels for 54 problems. The height has to follow from the number of rows.
- **Colors:** The color scale is logarithmic and uses one hue. Unsolved problems are
  gray and marked with a cross, so they can be recognized without color.

## Sketch from the prototype

The prototype is inspiration, not a specification. `costs` is a table with the cost of
solving each problem (rows) for each optimizer (columns), infinite if it was not solved.

```python
def problem_order(costs):
    """Easy problems first: solved by many optimizers, then low average log cost."""
    solved = np.isfinite(costs)
    log_cost = np.log(costs.where(solved))
    keys = pd.DataFrame({"n_solved": solved.sum(axis=1), "cost": log_cost.mean(axis=1)})
    return keys.sort_values(["n_solved", "cost"], ascending=[False, True]).index
```

The colors show `np.log10(costs)`. Cells of unsolved problems are drawn separately.

## Be careful

- **Many problems:** With 54 problems, the names fit next to the rows. With several
  hundred, the figure gets too long. The argument `group_by` can be `"problem"` or
  `"family"`. With `None`, it is `"problem"` for at most 100 problems and `"family"` for
  more. Names are only drawn for at most 100 rows. The limit of 100 is a proposal and
  can be changed if the plots of the implementation look better with another one.
  Backends that can show text when the mouse is over a cell always show the name there.
- **Until families exist** ([number 27](pr-27-training-validation-test.md)), each
  function is its own family.
- **A row for a family** shows the geometric mean of the costs of all its problems that
  the optimizer solved. If it did not solve all of them, the cell also gets a dot. If it
  solved none, the cell looks like an unsolved problem.
- **Missing results:** After `merge`, an optimizer can lack a problem. The cell stays
  empty and looks different from an unsolved problem. See "Common problems" in
  [number 12](pr-12-judging-results-and-cost-models.md).
- **Repetitions:** A cell shows the median cost of the repetitions that solved the
  problem. If fewer than half of them did, the problem counts as unsolved. This is only
  how a cell is drawn. Scores and reports follow the rules in
  [number 17](pr-17-repetitions.md).
- **`return_data=True`** returns one row per optimizer and problem, also if the plot
  shows families. It replaces `convergence_report` and `rank_report`, which are
  deprecated, see [number 20](pr-20-benchmark-summary-and-comparison-plot.md). The table
  therefore has the cost, whether the problem was solved, the number of parameters and
  the field `end` of the run, so that a solved problem, an unsolved one and an error can
  be told apart.

## Done when

The data is tested on a small example with an unsolved problem, with a family of two
problems of which one is solved, and with three repetitions. The plot works with all
backends, also for 300 problems, and is part of the reference documentation.
