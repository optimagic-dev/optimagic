# 5. Names of convergence options

**Needs:** nothing.

## Changes

Rename the options in the section on names in the list of algorithms to fix. Correct
types that allow 0 although the algorithm does not.

## Files

`optimizers/`.

## Done when

An old name gives the same result as the new one and shows a `FutureWarning` that
contains the new name. A test checks that all options that contain `tol` either follow
the naming rules or are listed with a reason.
