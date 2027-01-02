# 9. Plots with logs

**Needs:** [8](pr-08-multistart.md).

## Changes

History plots read an `OptimizeResult` from a new log and then use the same code as for
results. Old logs are supported until [number 10](pr-10-switch-to-new-logger.md).

## Files

`visualization/history_plots.py`.

## Done when

All history plots look the same for a result and for its log, also for multistart. If
the cost models from EP-04 are already available, they work with logs.

## Tests

In addition to the criteria above, `criterion_plot` with `AutodiffCostModel()` looks the
same for the result and the log of `tranquilo_ls(batch_size=4)`. This only applies if
the cost models from EP-04 are already available.
