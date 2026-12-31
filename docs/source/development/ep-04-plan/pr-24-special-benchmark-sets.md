# 24. Special benchmark sets

**Needs:** [21](pr-21-information-in-benchmark-function.md),
[27](pr-27-training-validation-test.md) and [30](pr-30-first-functions-in-rust.md). The
sets with kinks also need `"least_squares_small"` and `"least_squares_large"` from
[23](pr-23-general-benchmark-sets.md). `"undefined_regions"` also needs
[38](pr-38-failed-evaluations.md), see [number 22](#ep04-plan-undefined-derivatives).

## Changes

Four separate pull requests. As for [number 23](pr-23-general-benchmark-sets.md), each
one starts with a list for review.

1. **Likelihood functions:** about 20 more models for the sets from #722 and
   `"likelihood_constrained"`
1. **`"simulated_moments"`**
1. **`"kinks_small"` and `"kinks_large"`**
1. **`"undefined_regions"`**

## Files

optimagic-rust, and one new file per set in `benchmarking/`. Data are simulated in
Python and passed to the Rust functions. `SumOfAbsoluteValues` is written in Python.

## Likelihood functions

- #722 has 116 data sets, but 18 of them belong to binary logit and probit models and 11
  to Poisson regressions. New models are more valuable than more data sets. Candidates
  are nested logit, truncated regression, beta regression, bivariate probit, hurdle
  models, a Cox model, finite mixtures of regressions, hidden Markov models and state
  space models. All data sets of one model belong to the same family.
- **Sizes:** #722 divides small and large sets at 25 parameters, which is also the rule
  in the EP. One problem with exactly 25 parameters moves from `"likelihood_small"` to
  `"likelihood_large"`.
- **`"likelihood_constrained"`:** Mixture weights use `ProbabilityConstraint`,
  covariance matrices `FlatCovConstraint` or `FlatSDCorrConstraint`, and thresholds in
  ordered models `IncreasingConstraint`. The solution is the converted solution of the
  model in #722.

**Our experiment:** We ran L-BFGS-B, SLSQP, a truncated Newton method and MMA with
closed form gradients on the 232 problems of #722 (116 data sets, two start points
each), with at most 1,000 evaluations. Function values and gradients counted the same.
We divided the variation of the logarithmic cost ratios into differences between models,
between data sets of the same model and between start points. From this, we calculated
how many models are needed to detect savings of 20 percent:

| **Comparison**   | **Tolerance** | **One data set per model** | **Four data sets per model** |
| ---------------- | ------------- | -------------------------- | ---------------------------- |
| L-BFGS-B, Newton | `1e-3`        | 36                         | 19                           |
| L-BFGS-B, MMA    | `1e-3`        | 51                         | 31                           |
| L-BFGS-B, SLSQP  | `1e-3`        | 106                        | 70                           |
| Newton, MMA      | `1e-3`        | 52                         | 36                           |
| L-BFGS-B, Newton | `1e-5`        | 37                         | 21                           |
| L-BFGS-B, MMA    | `1e-5`        | 87                         | 58                           |
| L-BFGS-B, SLSQP  | `1e-5`        | 89                         | 47                           |
| Newton, MMA      | `1e-5`        | 107                        | 81                           |

With only 19 models, these numbers are not precise. Repeat the calculation with the
complete set.

**Do not use this experiment for statements about versions of the same optimizer.** We
also compared L-BFGS-B with different values of `limited_memory_storage_length`. This
seemed to require only three to six models. However, 45 to 66 percent of these runs were
identical and the average difference was at most 6 percent. A change that really saves
20 percent of the evaluations has more variable effects.

## Simulated moments

- The model simulates outcomes from the parameters and fixed random numbers. A residual
  is the difference between a simulated moment and the same moment in the data, for
  example the mean of the outcome times a regressor. The weighting matrix is diagonal.
- **Known solution:** The moments in the data are simulated with the true parameters and
  the same random numbers. The minimum is zero at the true parameters. It is not unique
  if the function is flat around it, so results are not judged by parameters
  (`identified=False`).
- **Three types of problems:** discrete outcomes lead to jumps, outcomes that are cut
  off lead to kinks, and continuous outcomes to smooth functions. The set mainly
  contains the first two. The documentation states the type of each problem.
- **Number of simulated persons:** It controls the size of the jumps. Use a small and a
  large number for some models.
- **Prototype:** For a probit model with four parameters and 1,000 persons, the function
  had 16 different values on a line with 2,001 points. L-BFGS-B and Nelder-Mead both
  stayed at their start point, which was a vector of zeros. For a Tobit model with the
  same data, both found the solution.
- The family is the one of the likelihood model.

## Kinks

One class converts a least-squares function to a scalar function:

```python
@dataclass(frozen=True)
class SumOfAbsoluteValues(BenchmarkFunction):
    function: BenchmarkFunction

    smoothing: float = 0.0
    """If positive, the absolute value of r is replaced by the smooth function
    sqrt(r**2 + smoothing**2) - smoothing."""

    @property
    def differentiable(self):
        return self.function.differentiable if self.smoothing > 0 else False

    def fun(self, x):
        r = self.function.fun(x)
        return float((np.sqrt(r**2 + self.smoothing**2) - self.smoothing).sum())
```

- `family`, `split`, `version`, `bounds` and the supported numbers of parameters are
  those of the original function.

- `jac` returns `jacobian.T @ np.sign(residuals)` without smoothing, which is the
  gradient wherever it exists. With smoothing, `np.sign(residuals)` is replaced by
  `residuals / np.sqrt(residuals**2 + smoothing**2)`.

- **Selection:** At least a third of the functions have residuals that are not all zero
  at the solution.

- **Solutions:** If all residuals are zero at the solution, it does not change. This is
  the case for 43 of our 65 functions. For the others, minimize the sum of additional
  variables `t` subject to `-t <= residuals <= t`. This problem is smooth. We tested it
  with SLSQP for eight functions. The result was never worse than that of Nelder-Mead.
  For `osborne_one`, it depended on the start point, so use several. Also reduce
  `smoothing` step by step, starting from the least-squares solution, and compare.

- **Our test of smoothing:** 24 problems from `"more_wild"` with residuals of zero at
  the solution, at most `100 * (n + 1)` evaluations, numerical derivatives. `smoothing`
  is relative to the root mean square of the residuals at the start parameters. Problems
  are judged by the function without smoothing and a tolerance of 0.03:

  | **`smoothing`** | **L-BFGS-B** | **SLSQP** | **BOBYQA** | **COBYLA** | **Nelder-Mead** | **Powell** |
  | --------------- | ------------ | --------- | ---------- | ---------- | --------------- | ---------- |
  | 0               | 62%          | 71%       | 58%        | 46%        | 46%             | 67%        |
  | 0.001           | 75%          | 88%       | 75%        | 50%        | 50%             | 71%        |
  | 0.01            | 96%          | 96%       | 75%        | 62%        | 50%             | 71%        |
  | 0.1             | 96%          | 96%       | 92%        | 75%        | 62%             | 71%        |

## Undefined regions

The set contains problems that cannot be created with the argument `undefined_regions`,
see [difficulties from practice](#ep04-difficulties). The list for review states for
each problem what is special about its region and which optimizers solve it. The
problems should be neither trivial nor hopeless: each one is solved by at least one of
several types of optimizers but not by all.

**All functions return `NaN` where they are undefined**, as the argument does, see
[number 22](pr-22-arguments-that-add-difficulties.md). They never raise an error. The
start parameters and the solution are always defined.

**Candidates.** These are suggestions for the list, not a selection. Aim for about 20
problems, with several from each group:

- **The function needs a logarithm or a square root of something that depends on the
  parameters.** Examples are the analytic center of a set of linear inequalities, which
  minimizes `-sum(log(b - A @ x))`, a maximum entropy problem with `x * log(x)`, and a
  normal likelihood in which the standard deviation is a linear function of the
  parameters. The function grows without limit near the boundary.
- **A matrix has to be positive definite.** Examples are the likelihood of a
  multivariate normal distribution with the entries of the covariance matrix as
  parameters, and a factor model. The boundary is curved, and the function is undefined
  where the Cholesky decomposition fails. The same models are part of
  `"likelihood_constrained"`, where the constraint is passed to optimagic. Here, it is
  hidden.
- **A time series model has to be stable.** Examples are an autoregressive model of
  order two, whose stable region is a triangle, and a GARCH model with
  `alpha + beta < 1`. The solution is close to the boundary if the data are persistent.
- **A calculation inside the function fails.** Examples are a fixed point iteration that
  does not converge for some parameters and a differential equation that cannot be
  solved for them. This is the typical case in structural models.
- **Only a narrow path is defined.** An example is the Rosenbrock function that is only
  defined close to its curved valley. This shows whether an optimizer can follow a path
  without leaving it.

[SOLAR](https://arxiv.org/abs/2406.00140) and the survey of
[Le Digabel and Wild (2015)](https://arxiv.org/abs/1505.07881) describe more cases. We
do not translate SOLAR, because it is a large simulator.

**Families:** A problem that uses a model from #722 belongs to the family of this model.

## Done when

As for [number 23](pr-23-general-benchmark-sets.md). For own functions, the
documentation explains the difficulty, and the known solution is derived or calculated
with several optimizers.
