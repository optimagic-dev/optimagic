# 16. Save and load results

**Needs:** [11](pr-11-benchmark-results.md).

## Changes

Add `save` and `load` for both formats and document the stable format.

## Files

`benchmarking/`, one new file for the stable format.

## Be careful

- `algorithm_output` can contain objects that cannot be pickled, see
  [number 11](pr-11-benchmark-results.md).
- The stable format has to contain everything that cost models need: `task`, `batches`,
  `overhead`, `solver_type` and the number of free parameters.

## Done when

Plots of results that were saved and loaded are the same as before, for both formats and
all problem types. A small file in the stable format is part of the tests and has to
stay readable. Files from an incompatible version raise a helpful error.
