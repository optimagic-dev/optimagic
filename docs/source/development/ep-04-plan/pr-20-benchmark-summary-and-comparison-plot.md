# 20. Add `benchmark_summary` and `comparison_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the values of `BenchmarkResult.end`.

## Changes

Add `benchmark_summary` and `comparison_plot` as described in the section "New plots and
reports" of the [EP](../ep-04-benchmarking.md).

## Files

`benchmarking/benchmark_reports.py`, one new file in `visualization/`,
`visualization/backends.py`.

## Be careful

- With a [dictionary of cost models](#ep04-several-cost-models), `comparison_plot` needs
  exactly two combinations of optimizer and cost model. These can also be one optimizer
  and two cost models.

## Background

The examples in the EP were created with a prototype. It made the following choices,
which the EP does not decide:

- **Axis of `comparison_plot`:** The logarithm has base two, and the ticks show the
  ratio itself, for example `1/2`, `1` and `2`.
- **Problems that only one optimizer solved** are drawn as hatched bars that reach the
  end of the axis. The number of problems that neither solved is part of the axis title.
- **Equal costs** lead to a bar without height.
- **"Best" in `benchmark_summary`** needs one tolerance. The prototype used the default
  of `y_precision`. Several optimizers can have the lowest cost, so the column can add
  up to more than 100 percent.
- **"Used up budget"** is the share of runs with `end == "budget"`, also if the problem
  was solved before.

## Done when

As for [number 18](pr-18-solution-cost-plot.md). In addition, there is a test for
problems that were only solved by one of the two optimizers.
