# 13. Default budget

**Needs:** [2](pr-02-budgets-of-pygmo-algorithms.md),
[3](pr-03-budgets-of-other-algorithms.md), [6](pr-06-turn-off-convergence-criteria.md)
and [11](pr-11-benchmark-results.md).

## Changes

Rename `max_criterion_evaluations` with a deprecation, accept a function of the number
of parameters and set the new default. Add `store_params`.

## Files

`benchmarking/run_benchmark.py`.

## Background

- With 100 parameters, 100,000 evaluations need about 80 megabytes if parameters are
  stored.
- The time for parallel batches grows with the length of the history until
  [number 26](pr-26-workers-without-history.md) is merged. Measure without parallel
  optimizers or merge it first.

## Done when

The pull request contains measurements of run time, memory and file size for
`"more_wild"` and `"cartis_roberts"` with one fast and one slow optimizer. The default
is confirmed or changed based on them.
