# 23. General benchmark sets

**Needs:** [21](pr-21-information-in-benchmark-function.md) and
[27](pr-27-training-validation-test.md). The sets with constraints also need
[12](pr-12-judging-results-and-cost-models.md).

## Changes

Five separate pull requests for `"scalar_small"`, `"scalar_large"`, `"bounded"`,
`"linear_constraints"` and `"nonlinear_constraints"`. Each one starts with a list of
problems for review: name, number of parameters, difficulty, family, split, source and
license of the definition, source of the solution and why it was selected. Functions are
only implemented when the list is approved. If a set has more than 25 new functions, it
is split into two pull requests.

For `"bounded"`, `"linear_constraints"` and `"nonlinear_constraints"`, the list also
contains the solution and the function value without bounds or constraints. Only
problems where both are clearly different are accepted. Having bounds is not enough: for
example, `chemrctb` has bounds in CUTEst, but its minimum of zero is the same without
them.

Problems in `"linear_constraints"` have at most as many constraints as parameters, and
the constraints are linearly independent. Otherwise, optimagic cannot convert them.
Problems with linear and nonlinear constraints belong to `"nonlinear_constraints"`.

Both pull requests on constraints also resolve their part of issue
[#764](https://github.com/optimagic-dev/optimagic/issues/764), so that `scaling` works
for these sets.

## Files

One new file per set in `benchmarking/`, `.tools/benchmark_references/`,
`tests/optimagic/benchmarking/reference_values/`.

## Background

S2MPJ differs from the original CUTEst definition for ten problems. They are listed in
the section on [existing projects](#ep04-existing-projects). Use the original files for
them.

## Done when

All functions agree with their original definition, derivatives agree with numerical
ones, and no optimizer finds a better value than the stored solution. At least three
suitable optimizers run on the whole set, and the profile is part of the pull request.

For `"bounded"`, `"linear_constraints"` and `"nonlinear_constraints"`, a test checks for
each problem that the function has a clearly lower value at a stored point outside of
the bounds or constraints.
