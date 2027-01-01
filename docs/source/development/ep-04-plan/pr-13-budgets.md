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
  `target_precision=1e-7` and the values `"target"` and `"budget"` of
  `BenchmarkResult.end`.
- Add `max_cost`, `cost_model` and `target_precision` to `BenchmarkRunInfo`.
- Everything that judges results warns if `precision` is below the `target_precision` of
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
value are correct. "Target if exact" is the rule of the EP: only runs on problems with
an exact solution end at the target. We used a stored value of exactly zero as a
stand-in for an exact solution, which applies to 59 of the 107 problems. The percentages
in the EP come from this column. "Close" counts the cases that are cut off at `1e-7`
although their cost is within 20 times the lowest cost for the problem. "Problems lost"
are solved by no optimizer within the budget.

| **Budget**           | **Cost of all runs** | **With the target** | **Target if exact** | **Cut off, `1e-4`** | **Cut off, `1e-7`** | **Close** | **Problems lost** |
| -------------------- | -------------------- | ------------------- | ------------------- | ------------------- | ------------------- | --------- | ----------------- |
| `1000 * (n + 1)`     | 8,557,927            | 7,097,736           | 7,677,918           | 0                   | 0                   | 0         | 0                 |
| `500 * n`            | 4,980,725            | 4,113,110           | 4,489,734           | 6                   | 16                  | 2         | 1                 |
| `200 * (n + 1)`      | 2,400,656            | 2,011,570           | 2,199,569           | 27                  | 34                  | 9         | 2                 |
| `100 * (n + 1)`      | 1,373,892            | 1,159,827           | 1,269,641           | 46                  | 63                  | 26        | 3                 |
| `3000 * sqrt(n + 1)` | 3,707,524            | 3,031,770           | 3,347,258           | 10                  | 14                  | 4         | 2                 |
| `2000 * sqrt(n + 1)` | 2,696,689            | 2,214,927           | 2,446,363           | 17                  | 20                  | 4         | 2                 |
| `1000 * sqrt(n + 1)` | 1,578,479            | 1,292,613           | 1,436,367           | 28                  | 34                  | 9         | 2                 |
| `500 * sqrt(n + 1)`  | 929,858              | 765,702             | 851,628             | 51                  | 59                  | 19        | 5                 |
| 10,000               | 1,832,301            | 1,454,567           | 1,642,593           | 22                  | 22                  | 8         | 2                 |
| 5,000                | 1,145,781            | 890,061             | 1,017,035           | 39                  | 40                  | 11        | 5                 |
| 1,000                | 349,977              | 283,848             | 319,428             | 86                  | 107                 | 48        | 10                |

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
- **The target** for all problems reduced the cost by 49 percent on `"more_wild"` and by
  15 percent on `"cartis_roberts"`, where `scipy_neldermead` used up its budget for 51
  of 53 problems. With a target only for exact solutions, it is 29 and 9 percent, and 10
  percent for both sets together.
- **The first version of the EP** used the column "With the target" although its rule
  was already that only exact solutions are targets. The maintainer confirmed the rule
  on 2027-01-01, and the numbers were corrected.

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

  ```python
  # in the function that the optimizer calls, after the evaluation is stored
  cost += price_of_this_evaluation_or_batch
  if best_value <= target_value:
      ended_by = "target"
  elif cost >= max_cost:
      ended_by = "budget"
  if ended_by is not None:
      raise _RunEnded()

  # in run_benchmark, once per run
  try:
      raw_result = algorithm.solve_internal_problem(problem, start_x)
      end = "finished"
  except Exception:
      raw_result = None
      end = ended_by if ended_by is not None else "error"
  result = create_optimize_result(problem_info, problem.history, raw_result)
  ```

- **Do not look at the type of the error that comes out.** Remember in the internal
  problem why the run was ended (`ended_by` in the sketch). Any error that comes out
  afterwards belongs to it. We raised an error inside the function after six
  evaluations, for the 78 algorithms that were installed:

  | **Outcome**                                | **Algorithms**                                                                                                                                |
  | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
  | the run ended and our error came out       | 73                                                                                                                                            |
  | the run ended, but another error came out  | `nlopt_lbfgsb`, `nlopt_tnewton`, `nlopt_var` (nlopt's `runtime_error`), `nlopt_crs2_lm` (`SystemError`), `neldermead_parallel` (`ValueError`) |
  | the optimizer caught the error and went on | none                                                                                                                                          |

  All runs ended after one more call of the function, `ipopt` after two. The nevergrad
  algorithms and `tao_pounders` were not installed. The script is `end_run_test.py` in
  the notes of the EP.

- **Every later call raises the error again**, without evaluating the function. This
  covers libraries that call the function once more, like `ipopt`, and the algorithms we
  could not test. If an optimizer returns although the run was ended, the run still has
  `end="target"` or `end="budget"`.

- **Several cores:** With `n_cores` in `run_benchmark`, each run catches its error in
  its own process and returns the unfinished result. No error crosses a process.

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
  `target_precision=None`, a run only ends at the budget.

- **Earlier versions of this plan** had one target of nine digits
  (`target_precision=1e-9`) and later a second target for parameters
  (`target_x_precision`). The maintainer decided on 2026-12-31 that a run ends at the
  strictest default tolerance, and on 2027-01-01 that results are only judged by
  [function values](pr-12-judging-results-and-cost-models.md).

- **`end`** is `"error"` if the optimizer raised an error, `"target"` or `"budget"` if
  `run_benchmark` ended the run, and `"budget"` if the optimizer returned because its
  own limit for evaluations or iterations was reached. Otherwise, it is `"finished"`.

- **The warning for strict tolerances** belongs into `get_solution_costs` and
  `get_benchmark_data`, so every plot, report and score shows it. It appears once per
  call and names the tolerance, the target of the results and the argument that changes
  it. Results whose target is `None` never cause it.

- **Additional start points and difficulties** don't change the budget.

## Done when

- A test with one algorithm of every package, including nevergrad and `tao_pounders`,
  checks that a run ends at the budget with `end="budget"` and that the history contains
  at most two evaluations after the one that reached it.
- With the same budget, an optimizer that uses derivatives gets fewer evaluations than
  one that does not, and `tranquilo_ls(batch_size=4)` gets about four times as many as
  with a batch size of one.
- `max_criterion_evaluations=50` and `max_cost=50` with `cost_model="fun_evaluations"`
  lead to the same number of function evaluations, for `scipy_neldermead` and
  `scipy_lbfgsb`. The old argument shows a `FutureWarning`.
- A run on a problem with an exact solution ends with `end="target"`, and the last entry
  of its history is the evaluation that reached the target. With
  `target_precision=None`, it continues.
- `profile_plot` with `precision=1e-10` shows the warning for results with the default
  target, and not for results with `target_precision=None`.
- A cost model with `include_overhead=True` raises an error in `run_benchmark`.
- The pull request reports run time, memory and file size for `"more_wild"` and
  `"cartis_roberts"` with the default budget.

**Later:** When the first global set from [number 23](pr-23-general-benchmark-sets.md)
exists, the table above is repeated for it with global optimizers and multistart. The
default is then confirmed or changed. This is an [open question](#ep04-open-questions)
of the EP.
