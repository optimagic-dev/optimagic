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
    precision: Sequence[float] = (1e-1, 1e-3, 1e-5, 1e-7),
    confidence_level: float = 0.95,
    return_data: bool = False,
) -> pd.DataFrame: ...
```

The report has one row for each group that occurs in the results and these columns:

| **Column**                   | **Content**                                                         |
| ---------------------------- | ------------------------------------------------------------------- |
| "Families"                   | number of families in the group                                     |
| "Improved"                   | number of families whose value is below zero (candidate is cheaper) |
| "Worse"                      | number of families whose value is above zero                        |
| "Solved by both"             | share of cases that both versions solved                            |
| "Solved only by candidate"   | share of cases that only the candidate solved                       |
| "Solved only by baseline"    | share of cases that only the baseline solved                        |
| "Savings"                    | average savings, see below                                          |
| "Lower limit", "Upper limit" | limits of the confidence interval                                   |
| "Savings if both solved"     | the savings, calculated only from the cases that both solved        |

A case is one problem at one tolerance. The value of a family is defined below.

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
1. **"Improved" and "Worse"** count the families whose value is below or above zero. A
   family with a value of exactly zero counts for neither.
1. **The three shares** are calculated for each family first and then averaged over the
   families, so that each family has the same weight as in the savings. They add up to
   less than one if neither version solved some cases.
1. **"Savings if both solved"** repeats steps 2 to 5 with the cases that both versions
   solved. A problem without such a case and a family without such a problem are left
   out. It has no interval.

## Background

The maintainer asked whether the statistics are sound and whether others do the same.
The summary of the research with all sources is in the notes of the EP
(`improvement-report-literature.md`), the simulation in `interval_coverage.py`.

- **Nobody uses exactly this combination**, but each part is common, see the
  [EP](#ep04-improvement-report).

- **Coverage of 95 percent intervals** in a simulation with 4,000 data sets:

  | **Distribution of the family values** | **Families** | **t** | **Percentile bootstrap** | **Bootstrap-t** |
  | ------------------------------------- | ------------ | ----- | ------------------------ | --------------- |
  | normal                                | 10           | 95.0  | 90.1                     | 94.9            |
  | symmetric with outliers               | 10           | 95.5  | 89.1                     | 92.6            |
  | skewed (exponential)                  | 10           | 89.9  | 86.4                     | 93.9            |
  | skewed (exponential)                  | 60           | 93.8  | 93.0                     | 94.5            |
  | very skewed (lognormal)               | 10           | 83.3  | 79.4                     | 89.4            |
  | very skewed (lognormal)               | 60           | 89.7  | 89.4                     | 92.8            |

- **Bootstrap-t** is better for skewed values but worse with outliers, and its result
  depends on random numbers. The maintainer decided against it on 2027-01-01. The
  columns "Improved" and "Worse" cover the skewed case instead.

- **No p-values and no rank tests.** A rank test gives no estimate of the savings.

## Be careful

- **Families are the observations**, not problems or functions. Start points of the same
  function are not independent.
- **Do not draw with replacement.** In a simulation with ten families and 4,000
  repetitions, intervals from the percentiles of 1,000 draws contained the true value in
  89 percent of the cases for normally distributed values and in 86 percent for skewed
  ones. The intervals from the t distribution reached 95 and 90 percent. With 40
  families, both were between 93 and 94 percent.
- **A group with fewer than three families** gets no interval.
- **The docstring says what the interval means:** it describes other families of the
  same kind, it is only valid for a group that played no role in choosing the candidate,
  and it says nothing about the random numbers of the algorithms.
- **Do not add the three shares to the savings** or correct the savings with them. They
  are separate information.
- **Repetitions:** Average the logarithm of the cost over the repetitions of an
  optimizer on a problem first, as `cost_score` does. See the rules in
  [number 17](pr-17-repetitions.md).

## Done when

All columns are tested on results written by hand, with a case that only the candidate
solved, one that only the baseline solved and one that neither solved. If the candidate
solves the same cases at the same costs as the baseline plus one more case, "Savings" is
positive and "Savings if both solved" is zero.

Savings are tested on results written by hand, with unsolved problems and different
numbers of start points per function. If two equal algorithms with random results are
compared on ten families, 93 to 97 percent of the confidence intervals contain zero.
