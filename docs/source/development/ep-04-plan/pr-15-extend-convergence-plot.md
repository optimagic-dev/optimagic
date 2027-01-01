# 15. Extend `convergence_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the values of `BenchmarkResult.end`.

## Changes

Logarithmic axis, markers at the end of lines, lines for repetitions. The arguments
`normalize_distance` and `monotone` stay as they are. With `normalize_distance=False`,
the plot shows the absolute error, which the EP mentions as an option for users who know
which absolute error matters.

## Sketch from the prototype

The prototype that drew the example in the EP used the function below. It is
inspiration, not a specification. `cost` and `missing` are the arrays of one run: the
cost after each evaluation and the share of the improvement that is still missing.

```python
MARKERS = {
    "finished": "circle",  # ended by the optimizer
    "target": "star",  # solved
    "budget": "square",  # budget used up
    "error": "x",
}


def line_and_marker(cost, missing, end, precision):
    solved = np.flatnonzero(missing <= precision)
    if precision is not None and len(solved):
        stop = solved[0] + 1  # the line ends at the evaluation that solves the problem
        cost, missing, end = cost[:stop], missing[:stop], "target"
    return cost, missing, MARKERS[end]
```

- A line that is cut off because the problem is solved gets the marker for "solved",
  whatever the field `end` of the run says.
- On a logarithmic axis, a share of zero cannot be drawn. The prototype drew such values
  at a tenth of the `target_precision`.
- The legend has one entry per optimizer and one gray entry per marker.
- The example shows `osborne_one` and `osborne_two_bad_start`, because all four markers
  occur there.

## Files

`visualization/convergence_plot.py`, `visualization/backends.py`.

## Done when

There is a test for each type of marker. Plots work with all backends.
