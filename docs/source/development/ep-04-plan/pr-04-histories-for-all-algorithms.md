# 4. Histories for all algorithms

**Needs:** nothing.

## Changes

Issues [#768](https://github.com/optimagic-dev/optimagic/issues/768) and
[#769](https://github.com/optimagic-dev/optimagic/issues/769). `neldermead_parallel`
needs two batches per iteration, see [EP-05](#ep05-algorithms). Deprecate the option
`disable_history` of `mark.minimizer`, because no algorithm needs it anymore.

`neldermead_parallel`, `scipy_differential_evolution` and `scipy_brute` have an option
`batch_evaluator` that they use instead of `problem.batch_fun`. Remove it without a
deprecation period, as described in the [EP](#ep04-batch-evaluator). The argument
`batch_evaluator` of `minimize` replaces it. List the removal in `CHANGES.md` as a
breaking change.

## Files

`optimizers/scipy_optimizers.py`, `optimizers/neldermead.py`, `mark.py`,
`optimization/algorithm.py`.

## Background

- `neldermead_parallel` chooses the number of points per iteration based on `n_cores`.
  Different numbers of cores therefore lead to different points.
- Currently, each worker of `neldermead_parallel` evaluates one point and, depending on
  the result, a second one. The second points can only be submitted when all first
  points are known.

## Be careful

- Submit all points of a step with one call of `problem.batch_fun`. Several calls with
  one point each look like a serial optimizer, and cost models then charge too much.
- The nevergrad algorithms already use `problem.batch_fun` but were not installed when
  we tested the histories. Run them in an environment that contains nevergrad.

## Done when

For all algorithms, the number of function evaluations in the history is equal to the
number of calls if no numerical derivatives are used, on one and on several cores.
`neldermead_parallel` returns the same results as before on several problems, with one
and with several cores.
