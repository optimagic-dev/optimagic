# 23. General benchmark sets

**Needs:** [21](pr-21-information-in-benchmark-function.md),
[27](pr-27-training-validation-test.md) and [30](pr-30-first-functions-in-rust.md). The
sets with constraints also need [12](pr-12-judging-results-and-cost-models.md).

## Changes

Add the sets with functions from CUTEst, BBOB and SciPy, see the
[EP](#ep04-proposed-sets). There is one pull request per row. The order follows the
number of optimizers in optimagic that benefit:

| **Sets**                                         | **Suitable optimizers**    | **Different functions in the source** |
| ------------------------------------------------ | -------------------------- | ------------------------------------- |
| `"global_small"`, `"global_large"`               | 56 global ones             | 24 in BBOB, 104 in SciPy              |
| `"least_squares_small"`, `"least_squares_large"` | 7, and all scalar ones     | 177                                   |
| `"scalar_small"`, `"scalar_large"`               | all scalar ones            | 57                                    |
| `"scalar_bounded"`                               | 79 scalar ones             | 52                                    |
| `"least_squares_bounded"`                        | 6, and 79 scalar ones      | 42                                    |
| `"least_squares_global"`                         | global ones and multistart | 18 of our own functions, and more     |
| `"linear_constraints"`                           | 10, more for some problems | 96                                    |
| `"nonlinear_constraints"`                        | 10                         | 215                                   |

If a set has more than 40 new functions, it is divided into several pull requests.

1. **Start with a list for review:** name, number of parameters, family, split, source
   and license of the definition, source of the solution, and which
   [criterion](#ep04-selection) excludes a function that is not used. Functions are only
   implemented when the list is approved.
1. **Implement the calculations** in optimagic-rust and the classes and raw problems in
   optimagic, as in [number 30](pr-30-first-functions-in-rust.md). Derivatives have a
   closed form where this is reasonable. There is no Python version. Do not copy the
   code of S2MPJ, because it is generated automatically and hard to read.
1. **Add second derivatives** for all smooth functions from CUTEst, as the Hessian of
   the scalar function value. For least-squares functions, this is the Hessian of the
   sum of squares. Functions from other sources get them if the closed form is short.
   The global sets don't get them.
1. **Test them against the original** in optimagic-rust, with stored reference values
   for function values, first and second derivatives.
1. **Calculate and check the solutions**, see [below](#ep04-plan-solutions). The table
   with the results is part of the pull request.

The pull requests for the global sets add the copyright notices of COCO and SciPy to the
file from [number 21](pr-21-information-in-benchmark-function.md), see the section on
[licenses](#ep04-licenses).

Use all functions that meet the criteria, also if there are more than the 160 that the
EP aims for. The time per evaluation is not a criterion.

## Files

optimagic-rust, and one new file per set in `benchmarking/`. Data with more than about
50 numbers are stored in separate files that are part of the package.

## Background

**How we counted:** We used the classification file of CUTEst for all problems that are
part of S2MPJ and have a variable number of parameters or at most 150. Problems whose
names only differ in a number or in the endings `LS` and `NE` count as one function,
except for the collections of Hock and Schittkowski, Lukšan, and Moré, Garbow and
Hillstrom. This is only an estimate.

**S2MPJ differs from the original CUTEst definition for ten problems.** The section on
[rewriting problems](#ep04-rewriting) links to the list. Use the original files for
them. Some CUTEst files contradict the source they cite.
[Number 33](pr-33-correct-benchmark-functions.md) lists examples in `cartis_roberts.py`
and follows the source.

**Global functions**

- BBOB functions work with any number of parameters. COCO uses 2, 3, 5, 10, 20 and 40.
  Use one fixed instance per function, i.e. one shift and rotation. Several instances
  count as one function.

- SciPy's functions are in `benchmarks/benchmarks/go_benchmark_functions`. Of 213
  functions, 72 work with any number of parameters, 32 have a fixed number of at least
  three, 91 have exactly two and 18 have one. The last group is not used.

- At most a quarter of the problems in `"global_small"` have two parameters. The others
  have 3 to 24. `"global_large"` starts at 25.

- Many functions in SciPy are the sum of functions of one parameter. Prefer those that
  are not. Several are also part of BBOB or of our least-squares sets, for example
  Rastrigin, Rosenbrock, Meyer and Watson. They belong to the same family.

- **Shrink the bounds of all functions that are not from BBOB**, such that the solution
  is not in the center. For each parameter, draw the relative position `u` of the
  solution from a uniform distribution. The new region has the width
  `min((x - lower) / u, (upper - x) / (1 - u))` and starts at `x - u * width`, where `x`
  is the solution. A bound at which the solution lies does not change. This is done
  once. The new bounds are stored and never change. If there are several solutions, use
  one of them and check that the others are still correct or removed.

- **Start points of the global sets:** The functions from SciPy and BBOB have none. Draw
  one uniformly inside the final bounds of each problem, with fixed random numbers, and
  store it in the raw problem. `start_region` is the whole region inside the bounds.
  Additional start points are described in
  [number 21](pr-21-information-in-benchmark-function.md).

- **Our test:** We evaluated 102 functions from SciPy with at least three or any number
  of parameters in the center of their bounds. A problem counted as solved if the value
  was at most 0.001 above the solution, relative to the median of 200 random points. The
  center solved 45 percent of the problems before and 5 percent after shrinking. The
  regions kept 62 percent of their width on average.

**Bounds and constraints**

- For `"*_bounded"`, `"linear_constraints"` and `"nonlinear_constraints"`, the list also
  contains the solution and the function value without bounds or constraints. Only
  problems where both are clearly different are accepted. Having bounds is not enough:
  for example, `chemrctb` has bounds in CUTEst, but its minimum of zero is the same
  without them.
- **The seven Cartis-Roberts problems with bounds in CUTEst** (`chandheq`, `chemrcta`,
  `chemrctb`, `eigena`, `qr3d`, `qr3dbd` and `semicon2`) stay without bounds in all
  sets. Their solutions satisfy the bounds, so they fail this criterion. This is the
  decision for [#763](https://github.com/optimagic-dev/optimagic/issues/763) in the
  [EP](#ep04-proposed-sets). Do not add copies with bounds.
- Problems in `"linear_constraints"` can have more constraints than optimagic can
  convert, see the [EP](#ep04-proposed-sets). They are part of the set and are returned
  like all others. They fail for every algorithm and count as unsolved until optimagic
  passes linear constraints to algorithms. This is not part of the EP. Do not implement
  it here. The list for review states for each problem whether optimagic can convert it.
  The 96 functions in the table are not counted by this criterion yet. Problems with
  linear and nonlinear constraints belong to `"nonlinear_constraints"`.
- **Start points of problems with constraints** may violate nonlinear constraints, as in
  the sources. Results are judged with the merit value from
  [number 12](pr-12-judging-results-and-cost-models.md), which is defined for such start
  points.
- `"least_squares_global"` contains functions with several local minima. 18 of our
  functions are marked as `multimodal` in #751 (commit `1d741d35`); for 33, this is not
  known. The attribute is not kept, so take the list from there. Each problem gets
  finite bounds that contain several local minima, because global optimizers and
  multistart need them. The solution is not in their center.

(ep04-plan-solutions)=

## Solutions

A problem is only accepted with a solution. The list for review states which of the two
cases applies and contains the numbers behind it.

**Exact solutions (`exact=True`)** are known without an optimizer:

- All residuals are zero at parameters that we can state, or the source derives the
  minimum in closed form. This includes BBOB and the functions from SciPy whose minimum
  is stated in their code.
- We check them by evaluating the function at the stated parameters. The value may
  differ from the stated minimum by at most `1e-12` times the difference between the
  values at the start parameters and at the solution.
- No optimizer in the runs below may find a lower value.

**Best known solutions (`exact=False`)** are calculated by us:

- **Runs:** at least three algorithms from different packages that fit the problem, for
  example `scipy_lbfgsb` or `scipy_ls_trf`, `ipopt` and `nlopt_slsqp`. They use closed
  form derivatives and their strictest convergence criteria, from the original start
  parameters and from ten points in the start region.
- **Agreement:** At least two algorithms from different packages reach the lowest value,
  with a relative difference of at most `1e-8`.
- **Check of the point:** The gradient is zero, up to `1e-6` times the larger of one and
  the absolute function value. With bounds, this applies to the parameters that are not
  at a bound. With constraints, no constraint is violated by more than `1e-10`, and the
  gradient is a combination of the gradients of the active constraints.
- **Comparison with the source:** If the source states a value, ours is not higher by
  more than `1e-6`, relative to the larger of one and the absolute value. If it is, the
  function or the source is probably wrong. The problem stays out until this is
  explained.

**Problems that stay out**

- Problems for which these rules fail. The list names the rule.
- Functions in the global sets whose global minimum is not stated by the source. We do
  not certify global minima ourselves.

**When results are judged**, a lower value in the results replaces a best known solution
but never an exact one, see [number 12](pr-12-judging-results-and-cost-models.md). A
stored value therefore has to be correct to many more digits for exact solutions.

## Done when

- All functions agree with their original definition, derivatives agree with numerical
  ones, and no optimizer finds a better value than an exact solution.
- At least three suitable optimizers run on the whole set, and the profile is part of
  the pull request. For `"linear_constraints"`, this refers to the problems that
  optimagic can convert.
- For sets with bounds or constraints, a test checks for each problem that the function
  has a clearly lower value at a stored point outside of the bounds or constraints.
- The documentation of the set states for which optimizers and questions it is meant,
  and how many functions belong to each group.
