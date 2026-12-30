# 23. General benchmark sets

**Needs:** [21](pr-21-information-in-benchmark-function.md) and
[27](pr-27-training-validation-test.md). The set with nonlinear constraints also needs
[12](pr-12-judging-results-and-cost-models.md).

## Changes

Four separate pull requests for `"scalar_small"`, `"scalar_large"`, `"bounded"` and
`"nonlinear_constraints"`. Each one starts with a list of problems for review: name,
number of parameters, difficulty, family, split, source and license of the definition,
source of the solution and why it was selected. Functions are only implemented when the
list is approved. If a set has more than 25 new functions, it is split into two pull
requests.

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
