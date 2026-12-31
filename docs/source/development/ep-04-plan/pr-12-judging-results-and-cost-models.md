# 12. Judging results and cost models in benchmarks

**Needs:** [9](pr-09-cost-models.md) and [11](pr-11-benchmark-results.md).

## Changes

There are four pull requests, in this order. Each of them leaves all plots and reports
working.

1. **Judging in one place.** Add `get_benchmark_data` and `get_solution_costs` and use
   them in all existing plots and reports. Add `return_data` and the new default for
   `x_precision`. If no exact solution is known, the best value in the results is used
   if it is lower than the stored one. #751 implements this in
   `get_reference_solutions`, see [the plan](#ep04-plan-751).
1. **Cost models.** Add `cost_model`, including
   [dictionaries of cost models](#ep04-several-cost-models), and `max_cost` to all plots
   and reports. Deprecate `runtime_measure`. `run_benchmark` evaluates the points of a
   batch [one after the other](#ep04-parallel-costs).
1. **Constraints.** Add the [merit value](#ep04-judging-constraints),
   `BenchmarkResult.constraint_violation` and `BenchmarkProblemInfo.start_violation`.
1. **Judging by parameters.** Add `BenchmarkSolution.identified` and set it for all
   existing problems.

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

## Well identified problems

Judging by parameters only makes sense if the solution is unique and the function value
clearly reacts to the parameters. `identified=True` requires all of the following:

1. **The parameters at the solution are known** and the solution is exact.
1. **The solution is unique.** The source says so, or all runs of the tests of solutions
   that reach the function value of the solution with a tolerance of `1e-8` end at the
   stored parameters.
1. **A point that is not solved by parameters is not solved by function value.** Take
   the direction in which the function is flattest at the solution, i.e. the eigenvector
   of the smallest eigenvalue of its second derivative. For least-squares functions, use
   the Jacobian of the residuals instead. Move away from the solution in this direction
   by `1e-2` times the distance between start parameters and solution. The share of the
   improvement that is missing there has to be larger than `1e-4`. These are the default
   tolerances.

A script applies these rules to all problems and writes a table with the result of each
rule. The table is part of the pull request and is reviewed. Problems without known
parameters at the solution get `identified=False`. For functions that are added later,
the same script runs in [number 23](pr-23-general-benchmark-sets.md) and
[number 24](pr-24-special-benchmark-sets.md).

The EP states that 26 of 53 Moré-Wild problems are well identified. This number comes
from an earlier analysis whose list was not kept. Update the number in the EP if the
script gives a different one.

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
   EP lists.
1. **Cost models:** Costs are tested on results written by hand. With each value of
   `runtime_measure`, profiles are the same as after
   [number 1](pr-01-errors-in-benchmark-plots.md) and there is a `FutureWarning`.
1. **Constraints:** A point that clearly violates a constraint never solves a problem.
   For a problem whose start point violates a constraint and has a lower function value
   than the solution, the merit value of the start point is finite and larger than the
   best one, and a run that reaches the solution counts as solved.
1. **Judging by parameters:** Only problems with `identified=True` are used, and the
   plot shows how many were left out. On these problems, judging by parameters and by
   function value agree in at least 90 percent of the runs of three optimizers.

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
