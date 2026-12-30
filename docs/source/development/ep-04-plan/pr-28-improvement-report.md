# 28. Add `improvement_report`

**Needs:** [12](pr-12-judging-results-and-cost-models.md),
[27](pr-27-training-validation-test.md) and [33](pr-33-scalar-metrics.md).

## Changes

See the section on [overfitting](#ep04-overfitting).

## Files

`benchmarking/benchmark_reports.py`.

## Done when

Savings are tested on results written by hand, with unsolved problems and different
numbers of start points per function. If two equal algorithms with random results are
compared, about 95 percent of the confidence intervals contain zero.
