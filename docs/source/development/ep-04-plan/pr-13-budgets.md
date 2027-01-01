# 13. Budgets and the end of a run

**Needs:** [6](pr-06-turn-off-convergence-criteria.md),
[8](pr-08-create-optimize-result.md), [9](pr-09-cost-models.md),
[11](pr-11-benchmark-results.md) and [12](pr-12-judging-results-and-cost-models.md).

## Changes

See the section on [budgets](#ep04-budgets).

- Replace `max_criterion_evaluations` by `max_cost` and `cost_model`, with a
  deprecation. `max_cost` can be `None`, a number or a function of the number of
  parameters. `None` stands for `2000 * sqrt(n + 1)`.
- `run_benchmark` ends a run at the budget and at its target. Add
  `target_y_precision=1e-7`, `store_params` and the values `"target"` and `"budget"` of
  `BenchmarkResult.end`.
- Add `max_cost`, `cost_model` and `target_y_precision` to `BenchmarkRunInfo`.
- Everything that judges results warns if `y_precision` is below the
  `target_y_precision` of a result.

Budgets that are stored for each problem are not part of this pull request. The
[EP](#ep04-budgets) postpones them.

## Files

`benchmarking/run_benchmark.py`, `benchmarking/process_benchmark_results.py`,
`optimization/internal_optimization_problem.py`.

## Background

**Our test:** `scipy_lbfgsb`, `scipy_neldermead`, `nlopt_bobyqa`, `scipy_ls_trf`,
`nag_dfols` and `pounders` ran on the 54 problems in `"more_wild"`. All of them except
`pounders` ran on the 53 problems in `"cartis_roberts"` that need less than a
millisecond per evaluation. `pounders` needed more than two minutes per problem there.

- All convergence options were set to `1e-14`, and each run was ended at a cost of
  `1000 * (n + 1)`.
- Costs use the prices of `"autodiff"`. Derivatives were forward differences that the
  test calculated itself and counted as one evaluation of a derivative.
- **Pass a derivative of the right type.** A scalar optimizer ignores a derivative that
  is marked as least-squares and falls back to numerical derivatives with a warning. The
  first version of this test made that mistake for `scipy_lbfgsb`, so each function call
  of its numerical gradients was counted. The numbers here are from the corrected runs.
- Four runs raised an error and are not counted. One run of `nag_dfols` was ended after
  15 minutes. This leaves 585 runs.
- 497 runs solved their problem with a tolerance of `1e-4` and 464 with `1e-7`. 104 of
  the 107 problems were solved by at least one optimizer with `1e-7`.

The table shows what each rule would have cost in total and how many solved cases it
cuts off. "With the target" means that a run also ends when seven digits of the function
value are correct. "Close" counts the cases that are cut off at `1e-7` although their
cost is within 20 times the lowest cost for the problem. "Problems lost" are solved by
no optimizer within the budget.

| **Budget**           | **Cost of all runs** | **With the target** | **Cut off, `1e-4`** | **Cut off, `1e-7`** | **Close** | **Problems lost** |
| -------------------- | -------------------- | ------------------- | ------------------- | ------------------- | --------- | ----------------- |
| `1000 * (n + 1)`     | 8,557,927            | 7,097,736           | 0                   | 0                   | 0         | 0                 |
| `500 * n`            | 4,980,725            | 4,113,110           | 6                   | 16                  | 2         | 1                 |
| `200 * (n + 1)`      | 2,400,656            | 2,011,570           | 27                  | 34                  | 9         | 2                 |
| `100 * (n + 1)`      | 1,373,892            | 1,159,827           | 46                  | 63                  | 26        | 3                 |
| `3000 * sqrt(n + 1)` | 3,707,524            | 3,031,770           | 10                  | 14                  | 4         | 2                 |
| `2000 * sqrt(n + 1)` | 2,696,689            | 2,214,927           | 17                  | 20                  | 4         | 2                 |
| `1000 * sqrt(n + 1)` | 1,578,479            | 1,292,613           | 28                  | 34                  | 9         | 2                 |
| `500 * sqrt(n + 1)`  | 929,858              | 765,702             | 51                  | 59                  | 19        | 5                 |
| 10,000               | 1,832,301            | 1,454,567           | 22                  | 22                  | 8         | 2                 |
| 5,000                | 1,145,781            | 890,061             | 39                  | 40                  | 11        | 5                 |
| 1,000                | 349,977              | 283,848             | 86                  | 107                 | 48        | 10                |

- **Where the default cuts off:** Of the 20 cases, 16 are Cartis-Roberts problems. Nine
  belong to `nlopt_bobyqa`, five to `scipy_neldermead`, three to `nag_dfols`, two to
  `scipy_ls_trf` and one to `scipy_lbfgsb`.
- **How the budget should grow with `n`:** We compared rules of the form
  `c * (n + 1) ** p` with the same total cost as `1000 * sqrt(n + 1)`. With `p = 0`, 23
  cases were cut off at `1e-7`, with `p = 0.5`, 34, and with `p = 1`, 58. The problems
  have either at most 12 or at least 25 parameters, so this only shows that the budget
  should grow more slowly than `n`.
- **The cheapest solution** of a problem with `1e-7` cost between 0.2 and 706 times
  `n + 1`, with a median of 4.
- **The target** reduced the cost by 49 percent on `"more_wild"` and by 15 percent on
  `"cartis_roberts"`, where `scipy_neldermead` used up its budget for 51 of 53 problems.

**Other facts**

- With 100 parameters, 100,000 evaluations need about 80 megabytes if parameters are
  stored.
- The time for parallel batches grows with the length of the history until
  [number 26](pr-26-workers-without-history.md) is merged. Measure without parallel
  optimizers or merge it first.
- OptiProfiler also limits runs from outside. After the budget, its functions return the
  last value, and an error ends the run at twice the budget.

## Be careful

- **How a run is ended:** After each evaluation or batch, the function that the
  optimizer calls checks the cost and the target. If one of them is reached, it raises
  an internal error that only `run_benchmark` catches. The evaluation that reached the
  limit is part of the history. `minimize` never does this.
- **Libraries that catch errors:** Check for one algorithm of every package that the
  error ends the run. Some libraries catch errors in the functions they call. For them,
  raise the error again in every later evaluation, without evaluating the function, and
  end the run when the optimizer returns.
- **The cost of a run** is calculated with the `cost_model` of `run_benchmark` and the
  batches of the history, as in `History.get_costs` from
  [number 9](pr-09-cost-models.md). Add the price of each new evaluation or batch to a
  running total. Do not calculate the costs of the whole history after every evaluation.
- **`n`** is the number of free parameters, in the default budget, in a function that is
  passed as `max_cost` and in the prices.
- **Cost models that are not allowed:** A cost model with `include_overhead=True` and a
  dictionary of cost models raise an error that explains why.
- **The old argument:** `max_criterion_evaluations=k` becomes `max_cost=k` with
  `cost_model="fun_evaluations"`. This model counts every function evaluation as one,
  derivatives as zero, and ignores batches.
- **The limit of the optimizer itself:** Options whose names start with
  `stopping_maxfun` or `stopping_maxiter` are set to the budget divided by the price of
  a function evaluation, rounded up and multiplied by the option `n_cores` or
  `batch_size` of the algorithm if it has one. Options that the user set are not
  changed.
- **The target** only applies if the solution has `exact=True`. It is judged like all
  results in [number 12](pr-12-judging-results-and-cost-models.md): with the function
  value without noise, and with the merit value for problems with constraints. Runs with
  `disable_convergence=False` are never ended at the target. With
  `target_y_precision=None`, a run only ends at the budget.
- **Earlier versions of this plan** had one target of nine digits
  (`target_precision=1e-9`) and later a second target for parameters
  (`target_x_precision`). The maintainer decided on 2026-12-31 that a run ends at the
  strictest default tolerance, and on 2027-01-01 that results are
  [not judged by parameters](pr-12-judging-results-and-cost-models.md).
- **`end`** is `"error"` if the optimizer raised an error, `"target"` or `"budget"` if
  `run_benchmark` ended the run, and `"budget"` if the optimizer returned because its
  own limit for evaluations or iterations was reached. Otherwise, it is `"stopped"`.
- **The warning for strict tolerances** belongs into `get_solution_costs` and
  `get_benchmark_data`, so every plot, report and score shows it. It appears once per
  call and names the tolerance, the target of the results and the argument that changes
  it. Results whose target is `None` never cause it.
- **Additional start points and difficulties** don't change the budget.

## Done when

- With the same budget, an optimizer that uses derivatives gets fewer evaluations than
  one that does not, and `tranquilo_ls(batch_size=4)` gets about four times as many as
  with a batch size of one.
- `max_criterion_evaluations=50` and `max_cost=50` with `cost_model="fun_evaluations"`
  lead to the same number of function evaluations, for `scipy_neldermead` and
  `scipy_lbfgsb`. The old argument shows a `FutureWarning`.
- A run on a problem with an exact solution ends with `end="target"`, and the last entry
  of its history is the evaluation that reached the target. With
  `target_y_precision=None`, it continues.
- `profile_plot` with `y_precision=1e-10` shows the warning for results with the default
  target, and not for results with `target_y_precision=None`.
- A cost model with `include_overhead=True` raises an error in `run_benchmark`.
- The pull request reports run time, memory and file size for `"more_wild"` and
  `"cartis_roberts"` with the default budget.

**Later:** When the first global set from [number 23](pr-23-general-benchmark-sets.md)
exists, the table above is repeated for it with global optimizers and multistart. The
default is then confirmed or changed. This is an [open question](#ep04-open-questions)
of the EP.
