# 13. Budgets and the end of a run

**Needs:** [6](pr-06-turn-off-convergence-criteria.md),
[8](pr-08-create-optimize-result.md), [9](pr-09-cost-models.md) and
[11](pr-11-benchmark-results.md).

## Changes

See the section on [budgets](#ep04-budgets).

- Replace `max_criterion_evaluations` by `max_cost` and `cost_model`, with a
  deprecation. `max_cost` can be `None`, a number or a function of the number of
  parameters. `None` stands for `2000 * sqrt(n + 1)`.
- `run_benchmark` ends a run at the budget and at the target. Add `target_precision`,
  `store_params` and the values `"target"` and `"budget"` of `BenchmarkResult.end`.
- Add `max_cost`, `cost_model` and `target_precision` to `BenchmarkRunInfo`.
- Everything that judges results warns if a tolerance is below the `target_precision` of
  a result.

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
- Three runs raised an error and are not counted. One run of `nag_dfols` was ended after
  15 minutes. This leaves 586 runs.
- 490 runs solved their problem with a tolerance of `1e-4` and 462 with `1e-7`. 104 of
  the 107 problems were solved by at least one optimizer with `1e-7`.

The table shows what each rule would have cost in total and how many solved cases it
cuts off. "With the target" means that a run also ends when nine digits are correct.
"Close" counts the cases that are cut off at `1e-7` although their cost is within 20
times the lowest cost for the problem. "Problems lost" are solved by no optimizer within
the budget.

| **Budget**           | **Cost of all runs** | **With the target** | **Cut off, `1e-4`** | **Cut off, `1e-7`** | **Close** | **Problems lost** |
| -------------------- | -------------------- | ------------------- | ------------------- | ------------------- | --------- | ----------------- |
| `1000 * (n + 1)`     | 9,457,348            | 8,094,952           | 0                   | 0                   | 0         | 0                 |
| `500 * n`            | 5,552,328            | 4,725,288           | 8                   | 20                  | 3         | 1                 |
| `200 * (n + 1)`      | 2,743,681            | 2,366,610           | 28                  | 41                  | 12        | 2                 |
| `100 * (n + 1)`      | 1,591,975            | 1,391,686           | 47                  | 70                  | 27        | 4                 |
| `3000 * sqrt(n + 1)` | 4,150,575            | 3,522,907           | 13                  | 17                  | 4         | 2                 |
| `2000 * sqrt(n + 1)` | 3,042,857            | 2,599,100           | 19                  | 23                  | 4         | 2                 |
| `1000 * sqrt(n + 1)` | 1,795,988            | 1,542,620           | 29                  | 42                  | 12        | 3                 |
| `500 * sqrt(n + 1)`  | 1,061,301            | 914,031             | 48                  | 70                  | 27        | 6                 |
| 10,000               | 2,053,532            | 1,748,916           | 23                  | 27                  | 8         | 3                 |
| 5,000                | 1,276,500            | 1,061,937           | 36                  | 50                  | 18        | 6                 |
| 1,000                | 377,634              | 330,310             | 96                  | 130                 | 79        | 14                |

- **Where the default cuts off:** Of the 23 cases, 19 are Cartis-Roberts problems. Nine
  belong to `nlopt_bobyqa`, five to `scipy_neldermead`, four to `scipy_lbfgsb`, three to
  `nag_dfols` and two to `scipy_ls_trf`.
- **How the budget should grow with `n`:** We compared rules of the form
  `c * (n + 1) ** p` with the same total cost as `1000 * sqrt(n + 1)`. With `p = 0`, 31
  cases were cut off at `1e-7`, with `p = 0.5`, 42, and with `p = 1`, 66. The problems
  have either at most 12 or at least 25 parameters, so this only shows that the budget
  should grow more slowly than `n`.
- **The cheapest solution** of a problem with `1e-7` cost between 1 and 706 times
  `n + 1`, with a median of 4.
- **The target** reduced the cost by 35 percent on `"more_wild"` and by 13 percent on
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
  results in [number 12](pr-12-judging-results-and-cost-models.md): by the function
  value, without noise, and with the merit value for problems with constraints. Runs
  with `disable_convergence=False` are never ended at the target.
- **`end`** is `"error"` if the optimizer raised an error, `"target"` or `"budget"` if
  `run_benchmark` ended the run, and `"budget"` if the optimizer returned because its
  own limit for evaluations or iterations was reached. Otherwise, it is `"stopped"`.
- **The warning for strict tolerances** belongs into `get_solution_costs` and
  `get_benchmark_data`, so every plot, report and score shows it. It appears once per
  call and names the tolerance, the `target_precision` of the results and
  `target_precision=None`. Results with `target_precision=None` never cause it.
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
  `target_precision=None`, it continues.
- `profile_plot` with `y_precision=1e-10` shows the warning for results with the default
  target, and not for results with `target_precision=None`.
- A cost model with `include_overhead=True` raises an error in `run_benchmark`.
- The pull request reports run time, memory and file size for `"more_wild"` and
  `"cartis_roberts"` with the default budget.

**Later:** When the first global set from [number 23](pr-23-general-benchmark-sets.md)
exists, the table above is repeated for it with global optimizers and multistart. The
default is then confirmed or changed. This is an [open question](#ep04-open-questions)
of the EP.
