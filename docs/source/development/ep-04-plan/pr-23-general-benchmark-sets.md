# 23. General benchmark sets

**Needs:** [21](pr-21-information-in-benchmark-function.md),
[27](pr-27-training-validation-test.md) and [30](pr-30-first-functions-in-rust.md). The
sets with constraints also need [12](pr-12-judging-results-and-cost-models.md).

## Changes

Add the sets with functions from CUTEst, BBOB and SciPy, see the
[EP](#ep04-proposed-sets). There is one pull request per row. The order follows the
number of optimizers in optimagic that benefit:

| **Sets**                                         | **Suitable optimizers**      | **Different functions in the source** |
| ------------------------------------------------ | ---------------------------- | ------------------------------------- |
| `"global_small"`, `"global_large"`               | 56 global ones               | 24 in BBOB, 104 in SciPy              |
| `"least_squares_small"`, `"least_squares_large"` | 7, and all scalar ones       | 177                                   |
| `"scalar_small"`, `"scalar_large"`               | all scalar ones              | 57                                    |
| `"scalar_bounded"`                               | 79 scalar ones               | 52                                    |
| `"least_squares_bounded"`                        | 6, and 79 scalar ones        | 42                                    |
| `"least_squares_global"`                         | global ones and multistart   | 18 of our own functions, and more     |
| `"linear_constraints"`                           | all, or 85 with inequalities | 96                                    |
| `"nonlinear_constraints"`                        | 10                           | 215                                   |

If a set has more than 40 new functions, it is divided into several pull requests.

1. **Start with a list for review:** name, number of parameters, difficulty, family,
   split, source and license of the definition, source of the solution, and which
   [criterion](#ep04-selection) excludes a function that is not used. Functions are only
   implemented when the list is approved.
1. **Implement the functions** in optimagic-rust and their descriptions in optimagic, as
   in [number 30](pr-30-first-functions-in-rust.md). Derivatives have a closed form
   where this is reasonable. There is no Python version. Do not copy the code of S2MPJ,
   because it is generated automatically and hard to read.
1. **Test them against the original** in optimagic-rust, with stored reference values.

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

**S2MPJ differs from the original CUTEst definition for ten problems.** They are listed
in the section on [existing projects](#ep04-existing-projects). Use the original files
for them. Some CUTEst files contradict the source they cite.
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
- Problems in `"linear_constraints"` have at most as many constraints as parameters, and
  the constraints are linearly independent. Otherwise, optimagic cannot convert them.
  Problems with linear and nonlinear constraints belong to `"nonlinear_constraints"`.
- `"least_squares_global"` contains functions with several local minima. 18 of our
  functions are marked as `multimodal`; for 33, this is not known. Each problem gets
  finite bounds that contain several local minima, because global optimizers and
  multistart need them. The solution is not in their center.

## Done when

- All functions agree with their original definition, derivatives agree with numerical
  ones, and no optimizer finds a better value than an exact solution.
- At least three suitable optimizers run on the whole set, and the profile is part of
  the pull request.
- For sets with bounds or constraints, a test checks for each problem that the function
  has a clearly lower value at a stored point outside of the bounds or constraints.
- The documentation of the set states for which optimizers and questions it is meant,
  and how many functions belong to each group.
