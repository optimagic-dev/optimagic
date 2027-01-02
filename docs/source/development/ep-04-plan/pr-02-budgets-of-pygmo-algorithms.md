# 2. Fix pygmo algorithms that don't respect budgets

**Needs:** nothing.

## Changes

All changes in the section on pygmo in the
[list of algorithms to fix](algorithms-to-fix.md).

## Files

`optimizers/pygmo_optimizers.py`.

## Done when

A test runs each pygmo algorithm with two different limits and counts the calls of the
function. No algorithm exceeds the limit by more than one generation.
