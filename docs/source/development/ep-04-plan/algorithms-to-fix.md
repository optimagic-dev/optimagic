# Algorithms to fix for EP-04

This document belongs to [EP-04](#eepbenchmarking). It lists algorithms that do not
respect their stopping criteria, cannot turn off their convergence criteria or do not
collect a history. `run_benchmark` ends runs itself at the budget, but users of
`minimize` rely on these options, so the algorithms have to be fixed. Remove entries
when they are fixed, and delete this document when it is empty.

**How the list was created:** On 2026-12-28, we ran the 78 algorithms that were
installed on one small problem with three parameters (`box_3d` from the Moré-Wild set)
and bounds from -20 to 20, if the algorithm supports them. We counted the calls of the
function, once with a limit of 300 and once with 3,000 evaluations. Closed form
derivatives were used where they exist. `pounders` raised an [error](#ep04-pounders).
The nevergrad optimizers and `tao_pounders` were not installed and still have to be
tested. Algorithms can have problems that did not show up on this problem.

| **Section**                         | **Pull request**                                                                     |
| ----------------------------------- | ------------------------------------------------------------------------------------ |
| Limits on the number of evaluations | [2](pr-02-budgets-of-pygmo-algorithms.md), [3](pr-03-budgets-of-other-algorithms.md) |
| Missing histories                   | [4](pr-04-histories-for-all-algorithms.md)                                           |
| Names of convergence options        | [5](pr-05-names-of-convergence-options.md)                                           |
| Very strict convergence criteria    | [6](pr-06-turn-off-convergence-criteria.md)                                          |
| Start parameters close to bounds    | [3](pr-03-budgets-of-other-algorithms.md)                                            |
| Random numbers without seed         | [3](pr-03-budgets-of-other-algorithms.md)                                            |

## Limits on the number of evaluations

**Goal:** Every algorithm has the option `stopping_maxfun` and does not exceed it by
more than one batch or generation. If a library only has a limit on iterations, the
wrapper calculates the number of iterations from the limit and the number of evaluations
per iteration. Where this is not possible, the documentation of the algorithm says so.

47 of 92 algorithms do not have the option. For these, `run_benchmark` uses the number
as limit for iterations.

### pygmo

One generation evaluates the whole population, which has at least 64 members for most of
these algorithms. The number of generations has to be calculated from `stopping_maxfun`
and the size of the population.

| **Algorithm**               | **Calls, limit 300** | **Calls, limit 3,000** | **Remark**                                  |
| --------------------------- | -------------------- | ---------------------- | ------------------------------------------- |
| `pygmo_bee_colony`          | 24,041               | 240,041                | two evaluations per member and generation   |
| `pygmo_gwo`                 | 19,265               | 192,065                |                                             |
| `pygmo_sga`                 | 19,265               | 192,065                |                                             |
| `pygmo_gaco`                | 19,265               | 192,065                | has `stopping_maxfun`, but it has no effect |
| `pygmo_pso`                 | 12,041               | 120,041                |                                             |
| `pygmo_pso_gen`             | 12,041               | 120,041                |                                             |
| `pygmo_de1220`              | 17,217               | 9,345                  | second run converged earlier                |
| `pygmo_sade`                | 9,921                | 6,785                  | second run converged earlier                |
| `pygmo_mbh`                 | 10,453               | 14,183                 | no limit at all                             |
| `pygmo_xnes`                | 3,841                | 3,713                  | converged                                   |
| `pygmo_de`                  | 3,361                | 3,121                  | converged                                   |
| `pygmo_simulated_annealing` | 3,065                | 3,065                  | no limit at all                             |
| `pygmo_cmaes`               | 1,345                | 1,409                  | converged                                   |
| `pygmo_ihs`                 | 341                  | 3,041                  | only the initial population is not counted  |
| `pygmo_sea`                 | 341                  | 3,041                  | only the initial population is not counted  |

### Other algorithms

| **Algorithm**                  | **Calls, limit 300** | **Calls, limit 3,000** | **Remark**                                                                      |
| ------------------------------ | -------------------- | ---------------------- | ------------------------------------------------------------------------------- |
| `scipy_brute`                  | 8,001                | 8,001                  | the size of the grid determines the number of evaluations                       |
| `scipy_differential_evolution` | 2,398                | 2,795                  | only has a limit on iterations                                                  |
| `bhhh`                         | 2,225                | 22,281                 | includes calls for numerical derivatives; rewritten in [#728]                   |
| `scipy_basinhopping`           | 2,036                | 2,030                  | no limit at all                                                                 |
| `pygad`                        | 2,021                | 2,021                  | runs `num_generations=50` generations                                           |
| `nag_pybobyqa`                 | 413                  | 413                    | the option is called `stopping_max_criterion_evaluations` and is not found      |
| `neldermead_parallel`          | 374                  | 374                    | only has a limit on iterations                                                  |
| `scipy_shgo`                   | 385                  | 3,212                  | exceeds `stopping_maxfun`, probably because a local optimization is not stopped |

The following algorithms did not exceed the limit in our test, but only have a limit on
iterations: `bayes_opt`, `fides`, all `gfo_*` and `pyswarms_*` algorithms, `ipopt`,
`pounders`, `tao_pounders`, `scipy_bfgs`, `scipy_cobyla`, `scipy_conjugate_gradient`,
`scipy_newton_cg`, `scipy_slsqp` and `scipy_trust_constr`. For `scipy_cobyla` and most
`gfo_*` algorithms, one iteration is one evaluation, so the option only needs another
name.

## Missing histories

These algorithms do not collect a history and cannot be used in benchmarks.

| **Algorithm**                                 | **Issue** | **Remark**                                                                     |
| --------------------------------------------- | --------- | ------------------------------------------------------------------------------ |
| `scipy_differential_evolution`, `scipy_brute` | [#768]    | SciPy can use `problem.batch_fun` for whole batches                            |
| `neldermead_parallel`                         | [#769]    | workers do up to two evaluations in a row, so each iteration needs two batches |

## Names of convergence options

**Goal:** All options that determine when an algorithm ends a run because it has
converged follow the names from [EP-03](#eepalignment): `convergence_ftol_*`,
`convergence_xtol_*` or `convergence_gtol_*`, where `*` is `abs`, `rel` or `scaled`.
Options with other purposes do not use these names.

| **Algorithm**                                             | **Current name**                                                           | **Problem**                                                                     |
| --------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `pygmo_cmaes`, `pygmo_de1220`, `pygmo_sade`, `pygmo_xnes` | `ftol`, `xtol`                                                             | no prefix                                                                       |
| `pygmo_de`                                                | `convergence_criterion_tolerance`, `convergence_relative_params_tolerance` | old names                                                                       |
| `pygmo_compass_search`                                    | `stop_range`                                                               | no prefix                                                                       |
| `bhhh`                                                    | `converence_gtol_abs`                                                      | typo; rewritten in [#728]                                                       |
| `scipy_direct`                                            | `volume_hyperrectangle_tolerance`, `length_hyperrectangle_tolerance`       | no prefix                                                                       |
| `nag_pybobyqa`                                            | `stopping_max_criterion_evaluations`                                       | old name of `stopping_maxfun`                                                   |
| `ipopt`                                                   | `acceptable_tol`, `dual_inf_tol` and others                                | several tolerances without prefix; decide which ones are convergence criteria   |
| `scipy_powell`                                            | `convergence_xtol_rel`                                                     | is the precision of the line searches; a strict value makes the algorithm worse |

The minimal trust region radius of `nag_dfols`, `nag_pybobyqa`, `tranquilo` and
`pounders` has three different names. It is also a convergence criterion and should have
the same name everywhere.

## Very strict convergence criteria

**Goal:** All convergence criteria can be set to the smallest value that their type
allows. The algorithm then runs until it reaches another limit or cannot improve any
further. In the second case, it returns the best point and does not raise an error.

| **Algorithm**                                 | **What happens if all tolerances are 0**                                                                 |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `nlopt_bobyqa`, `nlopt_newuoa`, `nlopt_slsqp` | raises `RoundoffLimited`; should return the best point                                                   |
| `scipy_ls_lm`                                 | raises an error; tolerances have to be larger than the machine precision, but the type allows 0          |
| `ipopt`                                       | raises an error; `convergence_ftol_rel` has to be positive, but the type allows 0                        |
| `nag_dfols`                                   | returns no function value if the minimal trust region radius is 0                                        |
| `nag_pybobyqa`                                | stops with an error message about a singular matrix, but returns a result                                |
| `tranquilo_ls`                                | still ends its runs because the function value does not change; has its own option `disable_convergence` |
| `nevergrad_cmaes`                             | convergence criteria restart the algorithm instead of ending the run, see [#750]                         |

(ep04-pounders)=

## Start parameters close to bounds

`pounders` raises the error "Starting points + delta > upper bounds" if the start
parameters are closer to an upper bound than the initial trust region radius. In our
test, one start value was equal to the upper bound. The algorithm should reduce the
radius or evaluate the first points in the other direction.

## Random numbers without seed

`nevergrad_randomsearch` uses random numbers but does not have the option `seed`. It
needs the option to be repeated in benchmarks.

[#728]: https://github.com/optimagic-dev/optimagic/pull/728
[#750]: https://github.com/optimagic-dev/optimagic/issues/750
[#768]: https://github.com/optimagic-dev/optimagic/issues/768
[#769]: https://github.com/optimagic-dev/optimagic/issues/769
