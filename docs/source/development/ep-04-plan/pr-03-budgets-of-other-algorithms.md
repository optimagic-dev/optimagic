# 3. Fix other algorithms that don't respect budgets

**Needs:** nothing. It uses the test from
[number 2](pr-02-budgets-of-pygmo-algorithms.md). Whichever of the two is merged first
adds the test.

## Changes

All other algorithms in the section on evaluation limits of the
[list of algorithms to fix](algorithms-to-fix.md):

- Algorithms that exceeded the limit in our test.
- Algorithms that only have a limit on iterations. They get the option
  `stopping_maxfun`, also if they did not exceed the limit in our test.
- The nevergrad algorithms and `tao_pounders`, which were not installed in our test. Run
  the test from [number 2](pr-02-budgets-of-pygmo-algorithms.md) and fix those that
  fail.

There are two small fixes in the same files: `pounders` works with start parameters
close to upper bounds, and `nevergrad_randomsearch` gets the option `seed`.

`Py-BOBYQA` should be coordinated with
[#746](https://github.com/optimagic-dev/optimagic/pull/746) and `bhhh` with
[#728](https://github.com/optimagic-dev/optimagic/pull/728).

## Files

`optimizers/`.

## Be careful

- Fix the limit in the algorithm or its wrapper. `run_benchmark` ends runs itself since
  [number 13](pr-13-budgets.md), but users of `minimize` rely on the limits of the
  algorithms.
- One iteration can be many evaluations. The test has to count calls of the function and
  not read a number from the result of the library.

## Done when

The test from [number 2](pr-02-budgets-of-pygmo-algorithms.md) covers all algorithms.
Algorithms that cannot respect a limit are listed in the test with a reason. Another
test starts `pounders` at an upper bound.
