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
1. **Local algorithms with derivatives** (20). Read documentation and source code as
   described [below](#ep04-plan-nan-test), set the field where the rule says so, and add
   a test for each algorithm with the field.
1. **Local algorithms without derivatives** (16), in the same way.
1. **Global algorithms** (56), in the same way.

## Files

`optimization/algorithm.py`, `mark.py`, `optimization/internal_optimization_problem.py`,
`optimization/error_penalty.py`, the wrappers in `optimizers/`,
`how_to_errors_during_optimization.ipynb`, the documentation of `AlgoInfo`.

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
- **Wrappers pass the signal that the library documents.** For example, the Python
  package of Ipopt has `CyIpoptEvaluationError` for a failed evaluation. Check in the
  documentation of each library what it expects. If it documents nothing, the wrapper
  passes `inf` and `NaN` as in the table.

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

## Which algorithms get the field

The maintainer decided on 2027-01-02 that documentation and source code decide, not a
test of all algorithms. An algorithm gets the field if one of the following is shown,
for function values and, if the algorithm uses derivatives, also for derivatives:

1. **A documented reaction.** The documentation of the library says what happens after a
   failed evaluation, and the algorithm continues.
1. **An explicit branch.** The source code checks whether a value is finite and then
   rejects the step, shortens it or skips the point.
1. **Only comparisons.** The algorithm uses function values only to decide which of two
   points is better: for sorting, selecting or accepting points. `inf` is then the worst
   value and needs no special code.

**"Only comparisons" is meant narrowly.** The algorithm must not calculate with function
values. This excludes:

- differences or ratios of values, for example in an acceptance probability or in the
  ratio of actual to predicted improvement
- averages or weights that are calculated from values
- models that are fitted to values: interpolation, regression or a surrogate model
- line searches that interpolate between values

If an algorithm calculates with values at one place but has an explicit branch there,
rule 2 applies. The categories are a guide for where to look. The evidence is always the
documentation or the code of the version that we wrap.

**How to work**

- Go through the wrapper files one by one. There are 92 algorithms in 17 files, and
  algorithms of one library often share the relevant code.
- Read the code that our wrapper calls, in the version of our environment. For compiled
  libraries (NLopt, pygmo, TAO, the Fortran code behind SciPy), read the source code of
  that version in the repository of the library.
- If neither documentation nor source code gives a clear answer, the algorithm gets no
  field. Do not guess, and do not run a test instead.
- Store the evidence as a comment next to the field:

```python
supports_failed_evaluations = (True,)
# scipy 1.18.1, scipy/optimize/_lsq/trf.py, trf_bounds and trf_no_bounds:
# residuals that are not finite shrink the trust region and the step is repeated.
```

- The pull request and `how_to_errors_during_optimization` contain a table with one row
  per algorithm: field, kind of evidence, source, version.
- **One test per algorithm with the field.** It runs the algorithm on one problem with
  an undefined region that it reaches and checks that it solves the problem. Choose the
  region so that the algorithm reaches it, for example a ball on the line from the start
  parameters to the solution ([number 22](#ep04-plan-undefined-derivatives) has the
  rules for regions). If the test fails, the algorithm gets no field until the reason is
  known.

**Values and derivatives**

- A library can cope with a failed function value but not with a failed derivative.
  cyipopt 1.7.0 documents this for Ipopt (`cyipopt/exceptions.py`): an evaluation error
  in `objective` or `constraints` makes Ipopt cut the step, an error in `gradient`,
  `jacobian` or `hessian` ends the run with "Invalid number".
- Such an algorithm only gets the field if its wrapper can report a failed derivative as
  a failed function value of the same point. This needs the value and the derivative to
  be evaluated together before the value is returned, which costs a derivative for every
  rejected point. Try it for Ipopt and decide with the maintainer. Without it, Ipopt
  gets no field.
- `bhhh` always evaluates values and derivatives together and rejects the step if either
  fails.

**First findings** from the libraries in our environment. They are a start, not the
review:

| **Algorithm**                     | **Version**   | **Finding**                                                                                                                     | **Field**                 |
| --------------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `scipy_ls_trf`, `scipy_ls_dogbox` | scipy 1.18.1  | `_lsq/trf.py` and `_lsq/dogbox.py`: `if not np.all(np.isfinite(f_new))` sets the radius to a quarter of the step and continues  | yes                       |
| `fides`                           | fides 0.7.4   | `minimize.py`, `update_tr_radius`: a value that is not finite sets the ratio to zero, reduces the radius and rejects the step   | to check for the gradient |
| `ipopt`                           | cyipopt 1.7.0 | see above: recovers from a failed value, ends after a failed derivative                                                         | open                      |
| `nag_dfols`                       | DFO-LS 1.6.2  | `solver.py`: `NaN` in a step leads to `EXIT_EVAL_ERROR`, "NaN received from objective function evaluation"; no branch for `inf` | no                        |

## Background: the test that was dropped

An earlier version of this plan let a test decide: a script ran every algorithm on small
problems with undefined regions, once with the signal and once with the penalty, and an
algorithm got the field if it never crashed and solved at least as many problems with
the signal. It was dropped for three reasons: it says nothing about algorithms that
never reach a region, its result depends on where the regions are, and the 56 global
algorithms would have needed their own problems with bounds.

**Results of a prototype** with 33 local algorithms on three problems and a plane behind
the solution. They are the reason for `inf` as the signal for function values. Do not
use them to set the field:

| **Result with the signal**         | **With derivatives**                                                                                                                       | **Without derivatives**                                                                                            |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------ |
| as many solved as with the penalty | `ipopt`, `nlopt_lbfgsb`, `nlopt_slsqp`, `nlopt_var`, `scipy_bfgs`, `scipy_conjugate_gradient`, `nlopt_tnewton`, `nlopt_mma`, `nlopt_ccsaq` | `scipy_neldermead`, `scipy_powell`, `nlopt_neldermead`, `nlopt_sbplx`, `nlopt_praxis`, `nag_dfols`, `tranquilo_ls` |
| fewer solved than with the penalty | `scipy_lbfgsb`, `scipy_slsqp`, `scipy_truncated_newton`                                                                                    | `nag_pybobyqa`                                                                                                     |
| never reached the region           | `scipy_newton_cg`, `scipy_trust_constr`, `fides`, `iminuit_migrad`, `scipy_ls_trf`, `scipy_ls_lm`, `scipy_ls_dogbox`                       | `scipy_cobyla`, `nlopt_bobyqa`, `nlopt_newuoa`, `nlopt_cobyla`, `tranquilo`, `pounders`                            |

- No algorithm crashed, and none solved more cases with the signal than with the
  penalty. The plane behind the solution favors the penalty, because its slope leads
  away from the region.
- **The test and the source code disagree.** `scipy_ls_trf`, `scipy_ls_dogbox` and
  `fides` never reached the region but have an explicit branch. `nag_dfols` did as well
  with the signal as with the penalty but treats `NaN` as an error.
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
1. **The review of algorithms**
   - The table with field, kind of evidence, source and version is in the pull request
     and in the guide, and every field in the code has its comment.
   - For each algorithm with the field, a test runs it on one problem where it reaches
     the undefined region and checks that it solves the problem.
   - After the last pull request, #726, #717 and #575 are updated. The text of each
     comment is shown to a maintainer before it is posted.
