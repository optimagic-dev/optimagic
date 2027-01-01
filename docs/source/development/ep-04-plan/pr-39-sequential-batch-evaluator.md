# 39. The batch evaluator `"sequential"`

**Needs:** nothing.

## Changes

Add the built-in batch evaluator `"sequential"`, as described in the
[EP](#ep04-batch-evaluator). It evaluates the points one after the other and ignores
`n_cores`.

## Files

`batch_evaluators.py`, `typing.py`, `docs/source/reference/batch_evaluators.md`.

## Background

**[#684](https://github.com/optimagic-dev/optimagic/pull/684) is merged.** It added the
argument `batch_evaluator` to `minimize` and `maximize`, passes it on to
`InternalOptimizationProblem`, exports the protocol `om.BatchEvaluator` and removed the
option `batch_evaluator` of `tranquilo` and `tranquilo_ls`, which never had an effect.
What is still missing goes into follow-ups:

| **What we need**                                                                        | **Where**                                             |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| an evaluator that evaluates one point after the other                                   | this pull request                                     |
| `neldermead_parallel`, `scipy_differential_evolution` and `scipy_brute` lose the option | [number 4](pr-04-histories-for-all-algorithms.md)     |
| `run_benchmark` uses `"sequential"`                                                     | [number 12](pr-12-judging-results-and-cost-models.md) |
| field of `OptimizeOptions`                                                              | [number 35](pr-35-optimize-options.md)                |

**Three places choose a batch evaluator, and they stay separate:**

| **Place**                       | **What is evaluated in parallel**                                 |
| ------------------------------- | ----------------------------------------------------------------- |
| `minimize(batch_evaluator=...)` | the points of a parallel optimizer, the exploration of multistart |
| `MultistartOptions`             | the local optimizations of multistart                             |
| `NumdiffOptions`                | the function evaluations of a numerical derivative                |

## Be careful

- **`"sequential"` ignores `n_cores`.** The other evaluators with `n_cores=1` are not a
  replacement, because the optimizer passes its own number of cores to
  `problem.batch_fun`.
- **The evaluator must not change the history.** Batches are calculated from the
  submitted points and the batch size of the optimizer, see
  [number 7](pr-07-complete-histories.md). They are the same with every evaluator.
- **`BatchEvaluatorLiteral`** in `typing.py` is also used by `MultistartOptions` and
  `NumdiffOptions`. `"sequential"` is a valid value there as well.
- **[EP-05](#ep05-batches)** adds the argument `on_result` to all batch evaluators.
  Whichever pull request is merged second adds it to `"sequential"`.
- **The removed options are a breaking change** without a deprecation period, see the
  [EP](#ep04-compat-preliminary). The maintainer decided this on 2027-01-01. Do not add
  deprecation code for them.

## Done when

- `minimize` with `pounders(n_cores=4)` and `batch_evaluator="sequential"` evaluates the
  same points and has the same batches in its history as with `"joblib"`. It starts no
  worker processes.
- An unknown name raises an error that lists the valid names, including `"sequential"`.
