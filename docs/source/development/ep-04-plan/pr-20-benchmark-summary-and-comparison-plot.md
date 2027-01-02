# 20. Add `benchmark_summary` and `comparison_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the values of `BenchmarkResult.end`.

## Changes

Add `benchmark_summary` and `comparison_plot` as described in the section "New plots and
reports" of the [EP](../ep-04-benchmarking.md).

Deprecate `om.convergence_report` and `om.rank_report`, if
[number 18](pr-18-solution-cost-plot.md) is merged. Otherwise, number 18 does it. Both
show a `FutureWarning` that names `solution_cost_plot(results, return_data=True)` and
`benchmark_summary`, and keep working until version `0.7.0`. `traceback_report` stays.
Replace both reports in `how_to_benchmarking.ipynb`. The maintainer decided this on
2027-01-01: the reports are from 2023 (#462), and every plot now returns its data.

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
  of `precision`. Several optimizers can have the lowest cost, so the column can add up
  to more than 100 percent.
- **"Used up budget"** is the share of runs with `end == "budget"`, also if the problem
  was solved before.

## Sketch from the prototype

The prototype is inspiration, not a specification. `costs` is a table with the cost of
solving each problem (rows) for each optimizer (columns) at one tolerance, infinite if
it was not solved. `end` has the same shape and contains the field `end` of each run.

```python
def benchmark_summary(costs_by_tolerance, costs, end):
    out = pd.DataFrame(index=costs.columns)
    for tolerance, c in costs_by_tolerance.items():
        out[f"solved at {tolerance:.0e}"] = np.isfinite(c).mean()
    lowest = costs.min(axis=1)
    out["best"] = (costs.eq(lowest, axis=0) & np.isfinite(costs)).mean()
    out["used up budget"] = (end == "budget").mean()
    out["errors"] = (end == "error").sum()
    return out


def comparison_bars(costs, baseline, candidate):
    a, b = costs[baseline], costs[candidate]
    both = np.isfinite(a) & np.isfinite(b)
    ratio = np.log2(b[both] / a[both]).sort_values()  # below zero: candidate is cheaper
    only_candidate = costs.index[np.isfinite(b) & ~np.isfinite(a)]
    only_baseline = costs.index[np.isfinite(a) & ~np.isfinite(b)]
    n_neither = int((~np.isfinite(a) & ~np.isfinite(b)).sum())
    return ratio, only_candidate, only_baseline, n_neither
```

The example table in the EP changed on 2027-01-01, when only runs on problems with an
exact solution ended at the target: "Used up budget" rose from 7 to 19 percent for
`scipy_neldermead` and from 6 to 11 percent for `nlopt_bobyqa`, and one more run of
`scipy_lbfgsb` continued until it raised an error.

## Done when

As for [number 18](pr-18-solution-cost-plot.md). In addition, there is a test for
problems that were only solved by one of the two optimizers.
