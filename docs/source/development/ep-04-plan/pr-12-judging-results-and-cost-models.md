# 12. Judging results and cost models in benchmarks

**Needs:** [9](pr-09-cost-models.md) and [11](pr-11-benchmark-results.md).

## Changes

Add `get_benchmark_data` and `get_solution_costs` and use them everywhere. Add
`cost_model`, including [dictionaries of cost models](#ep04-several-cost-models), and
deprecate `runtime_measure`. `run_benchmark` evaluates the points of a batch
[one after the other](#ep04-parallel-costs). Add `max_cost`, `return_data`,
`BenchmarkSolution.identified`, the rule for constraints and the new default for
`x_precision`. If no exact solution is known, the best value in the results is used if
it is lower than the stored one. #751 implements this in `get_reference_solutions`, see
[the plan](#ep04-plan-751).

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
| `"walltime"`          | `cost_model="walltime"`  |                                      |

`minimize` always uses the batch evaluator `"joblib"`, which is set in
`optimization/optimize.py`. The internal variant for `run_benchmark` needs one that
evaluates the points one after the other and ignores `n_cores`. The options of the
optimizer stay unchanged, so it chooses the same points, and the batches in the history
are the same.

## Be careful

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

Costs and solved problems are tested on results written by hand. With each value of
`runtime_measure`, profiles are the same as after
[number 1](pr-01-errors-in-benchmark-plots.md) and there is a `FutureWarning`. A point
that violates a constraint never solves a problem.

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
