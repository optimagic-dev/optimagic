# 12. Judging results and cost models in benchmarks

**Needs:** [9](pr-09-cost-models.md) and [11](pr-11-benchmark-results.md).

## Changes

There are three pull requests, in this order. Each of them leaves all plots and reports
working.

1. **Judging in one place.** Add `get_benchmark_data` and `get_solution_costs` and use
   them in all existing plots and reports. Add `return_data` and remove judging by
   parameters (see below). If no exact solution is known, the best value in the results
   is used if it is lower than the stored one. #751 implements this in
   `get_reference_solutions`, see [the plan](#ep04-plan-751).
1. **Cost models.** Add `cost_model`, including
   [dictionaries of cost models](#ep04-several-cost-models), and `max_cost` to all plots
   and reports. Deprecate `runtime_measure`. `run_benchmark` evaluates the points of a
   batch [one after the other](#ep04-parallel-costs). Warn if results with different
   `run_id` are compared with a cost model that has `include_overhead=True`.
1. **Constraints.** Add the [merit value](#ep04-judging-constraints),
   `BenchmarkResult.constraint_violation` and `BenchmarkProblemInfo.start_violation`.

## Files

`benchmarking/`, `optimization/optimize.py`, `visualization/profile_plot.py`,
`visualization/convergence_plot.py`.

## Background

The costs of each evaluation come from `History.get_costs`, see
[number 9](pr-09-cost-models.md). This pull request translates `runtime_measure`:

| **`runtime_measure`** | **Prices**               | **Batches**                          |
| --------------------- | ------------------------ | ------------------------------------ |
| `"n_evaluations"`     | one for every evaluation | ignored, as with `"fun_evaluations"` |
| `"n_batches"`         | one for every evaluation | used, as in all cost models          |
| `"walltime"`          | the recorded times       | not needed                           |

`minimize` always uses the batch evaluator `"joblib"`, which is set in
`optimization/optimize.py`. The internal variant for `run_benchmark` needs one that
evaluates the points one after the other and ignores `n_cores`. The options of the
optimizer stay unchanged, so it chooses the same points, and the batches in the history
are the same.

## No judging by parameters

The maintainer decided on 2027-01-01 to remove judging by parameters completely: other
benchmarks don't do it. See the [EP](#ep04-judging-parameters) for the reasons.

- **Remove** everything that compares parameters with a solution: the values `"x"`,
  `"x_and_y"` and `"x_or_y"` of `stopping_criterion` and
  `distance_measure="parameter_distance"` in `convergence_plot`. They raise an error
  that says that results are only judged by function values and that `store_params=True`
  keeps the parameters for own analyses.
- **Deprecate** what is left of these arguments: `stopping_criterion="y"`, any value of
  `x_precision` together with it, and `distance_measure="criterion"` show a
  `FutureWarning` and are ignored until version `0.7.0`. `stopping_criterion=None`,
  which turns judging off today, is translated to `y_precision=None`.
- **`y_precision=None`** means that no problem counts as solved and lines are not cut.
- **Do not add** `BenchmarkResult.params_distance`, `BenchmarkSolution.identified`,
  `target_x_precision` or an argument `judged_by`. Earlier versions of this plan
  contained them.
- **Postponed: absolute tolerances and user-defined rules** for what counts as solved.
  Calculate the share of the improvement that is missing in one small private function
  that gets the function values of all evaluations and the information on the problem.
  An object with this method can then be made public later. Do not add an argument for
  it now.

**What we tested before the decision** (script `x_tolerance.py` in the notes of the
maintainer, runs of 2026-12-31). Six optimizers ran on `"more_wild"` and three on 53
problems of `"cartis_roberts"`, with the default budget and without a target. This is
only a record, in case the question comes up again.

- **Unique solutions:** 32 of 54 and 23 of 53 problems. All runs that reached the best
  function value with a tolerance of `1e-8` ended at the same parameters.
- **Function value clearly reacts to the parameters:** 19 and 15 of these problems. A
  step of `1e-2` times the start distance into the flattest direction loses more than
  `1e-6` of the improvement.
- **Square-root rule:** On these 34 problems, the median error in the parameters was 1
  to 2 times the square root of the share of the improvement that was missing. On all 55
  problems with a unique solution, it was 3 to 10 times the square root.
- **Definitions of the error** that we compared: Euclidean distance divided by the one
  at the start (today); largest error divided by the largest one at the start; each
  error divided by its own error at the start, with three ways to treat parameters that
  start at their solution. Verdicts differed in at most 4 of 192 and 4 of 69 runs.
- **Parameters that start at their solution:** 9 of 197 parameters in `"more_wild"` and
  167 of 1,875 in `"cartis_roberts"`, on 13 of the 55 problems.
- **Agreement:** On the 34 problems, judging by function values with `1e-4` and by
  parameters with `1e-2` gave the same verdict in 157 of 159 runs.
- **Cost of a target for parameters** of `1e-3` in addition to `target_y_precision`: 14
  percent on the 19 problems of `"more_wild"` and 7 percent on the 15 of
  `"cartis_roberts"`.

## Be careful

- **Wall time:** Benchmark plots and reports don't accept `cost_model="walltime"`. Only
  the old argument `runtime_measure="walltime"` shows wall time, until it is removed in
  version `0.7.0`. Its `FutureWarning` shows the replacement:
  `AutodiffCostModel(fun=..., include_overhead=True)`, where `fun` is the duration of
  the function of the user in seconds.
- **Constraints:** Use the merit value from the [EP](#ep04-judging-constraints) for all
  problems with bounds or constraints. The violation of a point is the largest absolute
  violation over all bounds, linear constraints and nonlinear constraints, without
  scaling. For an equality, it is the distance to the required value. It is calculated
  directly after the optimization and stored in `BenchmarkResult.constraint_violation`
  and `BenchmarkProblemInfo.start_violation`. The formula is the one in `_default_merit`
  in `python/optiprofiler/scoring.py` of OptiProfiler (BSD license, three clauses). Do
  not use the limits that are printed in its paper.
- **Merit values that are not finite:** A point with an undefined function value or
  violation has an infinite merit value. OptiProfiler does the same. If the merit value
  of the start point is infinite, the problem cannot be judged. Raise an error that
  names it.
- **Start points that violate constraints** make tolerances loose, because the merit
  value of the start point mainly consists of the penalty. With a violation of one, a
  tolerance of `1e-4` accepts every feasible point within about 10 of the solution. This
  is a known limit of the rule. Do not change the rule to avoid it. The list of each set
  with constraints states how many start points are affected.
- **The best merit value** follows the same rule as the best function value: the stored
  solution, or a lower merit value in the results if no exact solution is known.
- **Combine optimizers and cost models in one place.** `get_benchmark_data` and
  `get_solution_costs` return one more column with the name of the cost model. Plots and
  reports then only need the name of each line, for example "lbfgsb, autodiff". With a
  single cost model, it is the name of the optimizer.
- **Do not leave out combinations with identical costs.** The number of lines would
  depend on the results.

## Examples

**How much does tranquilo gain from more cores?** The optimizer has to run once per
batch size, but only needs one core:

```python
results = om.run_benchmark(
    problems,
    {
        "one core": om.algos.tranquilo_ls(),
        "four cores": om.algos.tranquilo_ls(batch_size=4),
        "eight cores": om.algos.tranquilo_ls(batch_size=8),
    },
)
om.profile_plot(results)
```

**Does the time of the optimizer matter?** `fun` has to be the same in both cost models:

```python
om.profile_plot(
    results,
    cost_model={
        "without overhead": AutodiffCostModel(fun=0.01),
        "with overhead": AutodiffCostModel(fun=0.01, include_overhead=True),
    },
)
```

## Done when

1. **Judging in one place:** Solved problems are tested on results written by hand. All
   existing plots and reports show the same as before, except for the changes that the
   EP lists. `profile_plot(results, stopping_criterion="x")` and
   `convergence_plot(results, distance_measure="parameter_distance")` raise the error
   described above. `stopping_criterion="y"` shows a `FutureWarning` and the same plot
   as without it.
1. **Cost models:** Costs are tested on results written by hand. With each value of
   `runtime_measure`, profiles are the same as after
   [number 1](pr-01-errors-in-benchmark-plots.md) and there is a `FutureWarning`.
1. **Constraints:** A point that clearly violates a constraint never solves a problem.
   For a problem whose start point violates a constraint and has a lower function value
   than the solution, the merit value of the start point is finite and larger than the
   best one, and a run that reaches the solution counts as solved.

## Tests

In addition to the criteria above:

- The profiles for `"n_batches"` are compared for `pounders` on one core and for
  `tranquilo_ls` with batch sizes of one and four. A test with only serial optimizers
  that evaluate one point at a time does not find errors in the translation.
- `pounders(n_cores=4)` has the same points and batches in `run_benchmark` and in
  `minimize`. `run_benchmark` does not start workers for it.
- Three optimizers and two cost models lead to six lines, also if one of the optimizers
  does not use derivatives.
- A dictionary with one cost model gives the same costs as the cost model itself.
