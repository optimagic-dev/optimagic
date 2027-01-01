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

- **Order:** Problems are sorted by the number of optimizers that solved them, then by
  the average logarithm of the cost.
- **Colors:** The color scale is logarithmic and uses one hue. Unsolved problems are
  gray and marked with a cross, so they can be recognized without color.

## Be careful

- **Many problems:** With 54 problems, the names fit below the plot. With several
  hundred, they don't. The argument `group_by` can be `"problem"` or `"family"`. With
  `None`, it is `"problem"` for at most 60 problems and `"family"` for more. Names are
  only drawn for at most 60 columns. Backends that can show text when the mouse is over
  a cell always show the name there.
- **Until families exist** ([number 27](pr-27-training-validation-test.md)), each
  function is its own family.
- **A column for a family** shows the geometric mean of the costs of all its problems
  that the optimizer solved. If it did not solve all of them, the cell also gets a dot.
  If it solved none, the cell looks like an unsolved problem.
- **Repetitions:** A cell shows the median cost of the repetitions that solved the
  problem. If fewer than half of them did, the problem counts as unsolved. This is only
  how a cell is drawn. Scores and reports follow the rules in
  [number 17](pr-17-repetitions.md).
- **`return_data=True`** returns one row per optimizer and problem, also if the plot
  shows families.

## Done when

The data is tested on a small example with an unsolved problem, with a family of two
problems of which one is solved, and with three repetitions. The plot works with all
backends, also for 300 problems, and is part of the reference documentation.
