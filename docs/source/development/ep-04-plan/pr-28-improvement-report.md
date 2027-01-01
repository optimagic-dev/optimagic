# 28. Add `improvement_report`

**Needs:** [12](pr-12-judging-results-and-cost-models.md),
[27](pr-27-training-validation-test.md) and [32](pr-32-scalar-metrics.md).

## Changes

See the section on the [report](#ep04-improvement-report).

## Files

`benchmarking/benchmark_reports.py`.

## Interface

```python
def improvement_report(
    results: BenchmarkResults,
    baseline: str,
    candidate: str,
    cost_model: CostModel | str = "autodiff",
    max_cost: float | Callable | None = None,
    y_precision: Sequence[float] = (1e-1, 1e-3, 1e-5, 1e-7),
    confidence_level: float = 0.95,
    return_data: bool = False,
) -> pd.DataFrame: ...
```

The report has one row for each group that occurs in the results and the columns
"Families", "Solved by both", "Savings", "Lower limit" and "Upper limit".

## Calculation

1. For each problem and tolerance, calculate the cost of both optimizers as in
   `cost_score` from [number 32](pr-32-scalar-metrics.md). Unsolved problems count as
   twice `max_cost`.
1. The value of a problem is the average of `log(cost_candidate / cost_baseline)` over
   the tolerances.
1. The value of a family is the average over its problems. All start points, sizes and
   functions of a family are problems of this family.
1. For each group with `m` families, `mean` and `std` are the average and the standard
   deviation of the values of the families, with `m - 1` in the denominator.
1. Savings are `1 - exp(mean)`. The limits are `1 - exp(mean ± t * std / sqrt(m))`,
   where `t` is the quantile of Student's t distribution with `m - 1` degrees of
   freedom. The upper limit of the logarithm gives the lower limit of the savings.

## Be careful

- **Families are the observations**, not problems or functions. Start points of the same
  function are not independent.
- **Do not draw with replacement.** In a simulation with ten families and 4,000
  repetitions, intervals from the percentiles of 1,000 draws contained the true value in
  89 percent of the cases for normally distributed values and in 86 percent for skewed
  ones. The intervals from the t distribution reached 95 and 90 percent. With 40
  families, both were between 93 and 94 percent.
- **A group with fewer than three families** gets no interval.
- **Repetitions:** Average the logarithm of the cost over the repetitions of an
  optimizer on a problem first, as `cost_score` does. See the rules in
  [number 17](pr-17-repetitions.md).

## Done when

Savings are tested on results written by hand, with unsolved problems and different
numbers of start points per function. If two equal algorithms with random results are
compared on ten families, 93 to 97 percent of the confidence intervals contain zero.
