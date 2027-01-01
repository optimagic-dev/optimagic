# 38. Failed evaluations

**Needs:** nothing. [Number 7](pr-07-complete-histories.md) marks failed evaluations in
the history. Whichever of the two is merged second connects them.

## Changes

All changes in the section on [failed evaluations](#ep04-failed-evaluations). This
implements [#726](https://github.com/optimagic-dev/optimagic/issues/726),
[#717](https://github.com/optimagic-dev/optimagic/issues/717) and the second point of
[#575](https://github.com/optimagic-dev/optimagic/issues/575). There are four pull
requests:

1. **The rules.** Add `supports_failed_evaluations` to `AlgoInfo` and to
   `om.mark.minimizer`, with the default `False`. Implement the rules below. No
   algorithm gets the field yet.
1. **Local algorithms with derivatives** (20). Run the [test](#ep04-plan-nan-test), set
   the field where the rule says so, and add a test for each algorithm with the field.
1. **Local algorithms without derivatives** (16), in the same way.
1. **Global algorithms** (56), in the same way.

## Files

`optimization/algorithm.py`, `mark.py`, `optimization/internal_optimization_problem.py`,
`optimization/error_penalty.py`, the wrappers in `optimizers/`, `.tools/` for the
script, `how_to_errors_during_optimization.ipynb`, the documentation of `AlgoInfo`.

## Today

Tested on a function that is undefined behind a plane:

| **Algorithm**                          | **`error_handling="raise"`** | **`error_handling="continue"`** |
| -------------------------------------- | ---------------------------- | ------------------------------- |
| `scipy_lbfgsb`, closed form derivative | error                        | error                           |
| `scipy_lbfgsb`, numerical derivative   | error                        | penalty                         |
| `scipy_neldermead`, `nlopt_bobyqa`     | `NaN` is passed on           | `NaN` is passed on              |

## The rules

An evaluation fails if the function or its derivative raises an error, or if the
function value or the derivative is not finite.

| **What happens**                               | **Without the field, `"raise"`** | **Without the field, `"continue"`** | **With the field, `"raise"`** | **With the field, `"continue"`** |
| ---------------------------------------------- | -------------------------------- | ----------------------------------- | ----------------------------- | -------------------------------- |
| the function or its derivative raises an error | error                            | penalty                             | error                         | signal                           |
| the value or the derivative is not finite      | error                            | penalty                             | signal                        | signal                           |

`"raise_strict"` behaves like `"raise"`.

**The signal that an algorithm with the field receives**

| **Method**    | **Result after a failed evaluation**                                                                 |
| ------------- | ---------------------------------------------------------------------------------------------------- |
| `fun`         | `inf`, or an array in which every entry is `inf` for least-squares and likelihood algorithms         |
| `jac`         | an array of `NaN` with the usual shape                                                               |
| `fun_and_jac` | if the value failed: `inf` and an array of `NaN`; if only the derivative failed: the value and `NaN` |
| batch methods | one result per point, as above; only the failed ones are replaced                                    |

- **The sign.** Algorithms always minimize, because optimagic changes the sign of a
  maximization. They therefore always receive `inf`. In the history and for the user, a
  failed value of a maximization is `-inf`.
- **The whole derivative is `NaN`**, also if only some of its entries were not finite.
  Wrappers therefore only have to check one thing.
- **Wrappers may translate the signal.** For example, the Python package of Ipopt has
  `CyIpoptEvaluationError` for a failed evaluation. Check in the documentation of each
  library what it expects.

## Be careful

- **Today's check runs after the error handling.** `_assert_finite_jac` is called after
  the `try` block in `_pure_evaluate_jac`, `_pure_evaluate_numerical_fun_and_jac` and
  `_pure_evaluate_fun_and_jac`. This is why `"continue"` has no effect on undefined
  derivatives. The message of its error stays as it is, including the parameters and the
  derivative in the format of the user.
- **Function values need a new check** in `_pure_evaluate_fun` and in the two methods
  that evaluate value and derivative. For least-squares and likelihood functions, the
  value is not finite if one of its entries is not finite. The error message has the
  same content as the one for derivatives. It also says that `error_handling="continue"`
  replaces such values by a penalty and that some algorithms handle them themselves.
- **A value that is better than everything fails as well.** `-inf` in a minimization is
  not finite. The algorithm receives the signal, not this value.
- **Numerical derivatives:** `first_derivative` is called with
  `error_handling="raise_strict"` and raises an error if the derivative contains `NaN`,
  and also if the function raised one. The two cases have to be separated: values that
  are not finite belong to the second row of the rules, an error of the function to the
  first.
- **`error_penalty` has priority.** With `"continue"` and an `error_penalty` that the
  user set, every algorithm gets the penalty, also those with the field. Without
  `"continue"`, `error_penalty` has no effect, as today.
- **The check at the start parameters does not change.** `_check_fun_is_finite_at_start`
  and `_check_derivatives_are_finite_at_start` in `optimization/optimize.py` raise an
  error for every algorithm.
- **The exploration of a multistart optimization** already replaces errors by infinity
  and never raises (`_pure_exploration_fun`). Values that are not finite get the same
  treatment there. Do not raise an error in the exploration.
- **Fixed parameters:** [#742](https://github.com/optimagic-dev/optimagic/pull/742)
  ignores undefined derivatives of fixed parameters. If it is merged, the check for
  derivatives runs after its correction.
- **The new BHHH** ([#728](https://github.com/optimagic-dev/optimagic/pull/728)) catches
  `UserFunctionRuntimeError` and tries a shorter step. With the field, it checks for the
  signal instead. If #728 is merged later than this pull request, it sets the field
  itself.
- **History and log:** A failed evaluation is stored with what the algorithm received,
  i.e. the penalty or the signal, and with the mark from
  [number 7](pr-07-complete-histories.md). The traceback is stored if there is one.
  `criterion_plot` and the benchmark plots must work with infinite values in a history.
- **Warnings:** With `"continue"`, a value or derivative that is not finite gives the
  same kind of warning as an error that was replaced by the penalty.

(ep04-plan-nan-test)=

## The test of all algorithms

A script in `.tools/` runs every algorithm that is installed in one of our environments.
It forces both ways for every algorithm, independent of the field.

- **Two ways:** the signal is passed on, or the function raises an error and
  `error_handling="continue"` replaces it by the penalty.
- **Problems for local algorithms:** ten small problems from `"more_wild"` with known
  parameters at the solution. Scalar algorithms get the sum of squares, least-squares
  algorithms the residuals. Algorithms with derivatives get closed form derivatives,
  which are written for this script if number 30 is not merged yet.
- **Undefined regions for local algorithms:** a plane behind the solution, as seen from
  the start parameters, at 1 and at 10 percent of the distance between start parameters
  and solution. The exact rule is in [number 22](#ep04-plan-undefined-derivatives). In
  addition, a ball around the middle of the line from the start parameters to the
  solution, with a radius of 10 percent of its length. This gives 30 cases per
  algorithm.
- **Problems for global algorithms:** the same ten problems with bounds. Each parameter
  can move from the smaller of its start value and its solution minus the distance
  between start parameters and solution to the larger of the two plus this distance. The
  undefined regions are the plane at 10 percent and ten balls with a radius of 10
  percent of the distance. Their centers are drawn once inside the bounds with a fixed
  seed, and balls that contain the start parameters or the solution are drawn again.
  Random algorithms run with three seeds, and each run counts as a case.
- **Budget:** `2000 * sqrt(n + 1)` evaluations, counted with the cost model
  `"autodiff"`. The script counts the costs itself, because this pull request does not
  need the cost models of [number 9](pr-09-cost-models.md).
- **Solved** means that the function value at the returned parameters differs from the
  one at the solution by at most `1e-6` times the difference between start and solution.
  For global algorithms, it is `1e-2`.
- **Cases that say nothing are dropped.** If no algorithm of a group solves a case in
  either way, the case is left out and listed.

An algorithm gets the field if all of the following hold:

1. With the signal, it never crashes, never hangs and never returns parameters that are
   not finite.
1. It evaluates an undefined point in at least five cases. Otherwise, we know nothing.
1. With the signal, it solves at least as many cases as with the penalty.

- **If an algorithm fails rule 3**, try whether its wrapper should translate the signal,
  for example to `NaN` as function value, and repeat the test with this wrapper.
- **The table** has one row per algorithm with the number of cases in which the region
  was reached and the number of solved cases for both ways. It is part of each pull
  request and of `how_to_errors_during_optimization`. Algorithms that fail rule 2 are
  listed, so that somebody can test them later with other problems.

**First results from a prototype** with 33 local algorithms on three problems and only
the plane:

| **Result with the signal**         | **With derivatives**                                                                                                                       | **Without derivatives**                                                                                            |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| as many solved as with the penalty | `ipopt`, `nlopt_lbfgsb`, `nlopt_slsqp`, `nlopt_var`, `scipy_bfgs`, `scipy_conjugate_gradient`, `nlopt_tnewton`, `nlopt_mma`, `nlopt_ccsaq` | `scipy_neldermead`, `scipy_powell`, `nlopt_neldermead`, `nlopt_sbplx`, `nlopt_praxis`, `nag_dfols`, `tranquilo_ls` |
| fewer solved than with the penalty | `scipy_lbfgsb`, `scipy_slsqp`, `scipy_truncated_newton`                                                                                    | `nag_pybobyqa`                                                                                                     |
| never reached the region           | `scipy_newton_cg`, `scipy_trust_constr`, `fides`, `iminuit_migrad`, `scipy_ls_trf`, `scipy_ls_lm`, `scipy_ls_dogbox`                       | `scipy_cobyla`, `nlopt_bobyqa`, `nlopt_newuoa`, `nlopt_cobyla`, `tranquilo`, `pounders`                            |

- No algorithm crashed, and none solved more cases with the signal than with the
  penalty. The plane behind the solution favors the penalty, because its slope leads
  away from the region. This is why the test also has balls.
- **`NaN` as function value** was worse than infinity for `scipy_powell`,
  `nlopt_neldermead`, `nlopt_sbplx`, `scipy_bfgs`, `scipy_conjugate_gradient`,
  `nlopt_mma` and `nlopt_ccsaq`. It was better for `scipy_lbfgsb`, which solved all
  three problems with it.
- **Not recovering:** With `NaN` passed on, `scipy_powell` evaluated 36 undefined points
  in its last 38 evaluations and returned `NaN` as parameters. `scipy_truncated_newton`
  evaluated 125 undefined points in its last 126 evaluations.
- `bhhh`, `tao_pounders`, `scipy_cobyqa` and all global algorithms were not part of the
  prototype.

## Done when

1. **The rules**
   - One test per cell of the table of rules, for a function value, a closed form
     derivative and a numerical derivative. The tests use two small algorithms that are
     defined in the tests, one with the field and one without.
   - A minimization receives `inf` and stores `inf`. A maximization receives `inf` and
     stores `-inf`. A least-squares algorithm receives an array of `inf`.
   - An algorithm of a user that is marked without the new argument works as before.
   - With `"continue"`, `scipy_lbfgsb` finishes on a function whose closed form
     derivative is `NaN` behind a plane. Before, it raised an error.
   - With the default, `scipy_neldermead` raises an error on a function that returns
     `NaN` behind a plane, and the message names `error_handling="continue"`.
   - A value or derivative that is not finite at the start parameters raises the same
     error as before.
   - An explicit `error_penalty` is used for an algorithm with the field.
   - The exploration of a multistart optimization does not raise an error for a value
     that is not finite.
   - `criterion_plot` works for a history with a failed evaluation.
   - The guide on errors describes the rules, the signal and the new field.
1. **The tests of algorithms**
   - The table is in the pull request and in the guide.
   - For each algorithm with the field, a test runs it on one problem where it reaches
     the undefined region and checks that it solves the problem.
   - After the last pull request, #726, #717 and #575 are updated. The text of each
     comment is shown to a maintainer before it is posted.
