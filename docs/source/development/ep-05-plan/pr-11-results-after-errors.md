# 11. Results after errors and interruptions

**Needs:** [8](pr-08-multistart.md).

## Changes

Add the attribute `optimize_result` and the note to exceptions.

## Files

`optimization/optimize.py`, `optimization/multistart.py`.

## Done when

Tests cover errors and `KeyboardInterrupt` in the function and in the derivative, with
and without multistart, and with and without a log. The interruption is tested for at
least one algorithm of each optional package.
