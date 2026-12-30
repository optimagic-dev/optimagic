# 20. Add `benchmark_summary` and `comparison_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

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

## Done when

As for [number 18](pr-18-solution-cost-plot.md). In addition, there is a test for
problems that were only solved by one of the two optimizers.
