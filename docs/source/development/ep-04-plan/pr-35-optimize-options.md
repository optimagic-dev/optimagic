# 35. `OptimizeOptions` and closed form derivatives

**Needs:** [34](pr-34-classes-for-benchmark-problems.md).

## Changes

Add `om.OptimizeOptions` as described in [EP-02](#eeptyping), and use it in
`run_benchmark`. Lists of algorithms and dictionaries with arguments of `minimize` are
deprecated until version `0.7.0`. `run_benchmark` uses closed form derivatives if a
problem has them. `use_closed_form_jac=False` in `OptimizeOptions` turns this off.

`optimize_options.py`, its tests and the processing of options in `run_benchmark.py` can
be taken from [#751](#ep04-plan-751).

## Files

`optimization/optimize_options.py`, `benchmarking/run_benchmark.py`,
`how_to_benchmarking.ipynb`.

## Background

- **The derivative depends on the optimizer:** a least-squares optimizer needs the
  jacobian of the residuals, a scalar one the gradient of their sum of squares.
  `BenchmarkFunction.jac(solver_type)` returns the right one or `None`.
- **Scaled problems** keep their derivatives if the scaler implements
  `unscale_derivative`. Noisy problems always use numerical derivatives.
- **Why it matters:** With closed form derivatives, L-BFGS-B needed 3 instead of 74
  seconds for all Cartis-Roberts problems with at most 500 evaluations.
- The existing functions only get derivatives in
  [number 30](pr-30-first-functions-in-rust.md) and
  [number 31](pr-31-all-other-functions-in-rust.md). Until then, the tests use small
  functions of their own.

## Be careful

- Options that users set in a configured algorithm, for example
  `om.algos.scipy_lbfgsb(stopping_maxfun=50)`, are currently overwritten by the defaults
  of `run_benchmark`. #751 corrects this in `_set_benchmark_defaults`.

- **`batch_evaluator`** is a field of `OptimizeOptions`, like every other argument of
  `minimize`. Its default is `None`, which `run_benchmark` replaces by `"sequential"` in
  [number 12](pr-12-judging-results-and-cost-models.md).

- **`error_handling`** has the default `"raise"`, as in `minimize`. It is passed on to
  `minimize` without changes. What it means for failed evaluations is decided in
  [number 38](pr-38-failed-evaluations.md).

## Done when

The old ways to pass options give the same results as the new ones and show a
`FutureWarning`. Tests check for a scalar and a least-squares optimizer that they
receive the right derivative, with and without scaling.
