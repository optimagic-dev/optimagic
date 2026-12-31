# 19. Add `accuracy_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

## Changes

Add the plot and remove `deviation_plot`.

## Files

One new file in `visualization/`, `visualization/deviation_plot.py`.

## Background

The example in the EP was drawn with a prototype:

- **Relation to profiles:** The share at `d` digits is the share of problems that are
  solved with a tolerance of `10 ** -d` within `max_cost`. This can be tested against
  `get_solution_costs`.
- **Lines:** The share is calculated on a grid of digits, and the points are connected,
  like the sloped lines in `profile_plot`.
- **Axis:** The x-axis ends at the `target_precision` of the results, which is nine
  digits by default. `run_benchmark` ends runs there, see [number 13](pr-13-budgets.md),
  so more digits are not informative. The example in the EP was drawn before this rule
  and goes further. Without a target, the axis ends at ten digits. Problems that were
  solved exactly are counted at every number of digits.

## Done when

As for [number 18](pr-18-solution-cost-plot.md). In addition, there is a test for a
problem that was solved exactly, because the number of correct digits is then infinite.
