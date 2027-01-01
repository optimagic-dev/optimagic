# 14. Extend `profile_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the values of `BenchmarkResult.end`.

## Changes

All changes in the section on [`profile_plot`](#ep04-profile-plot), and three changes
from other sections of the EP:

- The horizontal line for the share of problems that were solved by at least one
  optimizer, see [what counts as solved](#ep04-solved).
- The arguments `algorithm_subset` and `problem_subset`, as in `convergence_plot`.
- `palette` accepts a dictionary that maps optimizers to colors, in all plots.

Data profiles are [not added](#ep04-data-profiles). The documentation of `profile_plot`
says what replaces them and shows how to build one from `return_data=True`.

## Files

`visualization/profile_plot.py`, `visualization/backends.py`.

## Done when

The lines, including the point where they become dashed, are tested on a small example.
Plots work with all backends for one and several tolerances.
