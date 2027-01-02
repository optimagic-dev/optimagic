# 6. Turn off all convergence criteria

**Needs:** [5](pr-05-names-of-convergence-options.md).

## Changes

`disable_convergence=True` finds options by their names, as described in the
[EP](#ep04-convergence). Algorithms that raise an error because they cannot improve any
further return their best point instead.

## Files

`benchmarking/run_benchmark.py`, `optimizers/nlopt_optimizers.py`, and the modules of
the other algorithms that the [list of algorithms to fix](algorithms-to-fix.md) assigns
to this number.

## Background

- In a run with 54 problems, L-BFGS-B ended its runs because of its absolute gradient
  tolerance on 47 of them, although convergence criteria were turned off.
- Powell solves 34 instead of 39 problems if `convergence_xtol_rel` is very small,
  because this option is the precision of its line searches.
- `ipopt`, `nag_dfols` and `scipy_ls_lm` raise errors or return no result if all
  tolerances are zero. The details are in the
  [list of algorithms to fix](algorithms-to-fix.md).

## Done when

All algorithms run on one problem without errors. For algorithms with tolerances, a test
checks that all of them were changed. Powell solves at least as many Moré-Wild problems
as with its default options.
