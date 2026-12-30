# 8. Multistart

**Needs:** [7](pr-07-connect-loggers-and-histories.md).

## Changes

Each step has its own records. Local optimizations use the loggers from
`get_step_logger`. `run_explorations` returns an `ExplorationResult`.

## Files

`optimization/multistart.py`, `optimization/process_results.py`,
`logging/file_logger.py`.

## Be careful

- Each local optimization has its own history. Batches start at zero in each of them.

## Done when

With one and several cores, the result from the log is equal to the result of
`minimize`, and only one file is left at the end. After the main process was killed
during the exploration or during local optimizations, the log can be read and contains
the evaluations that were written.
