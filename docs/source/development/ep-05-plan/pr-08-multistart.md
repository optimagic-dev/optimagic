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
- **A step logger is sent to the worker and comes back with the result.** Pass the
  object that the worker returns to `merge_step_logger`, not the one that was sent. A
  step logger can keep records in memory, for example a logger for a service that cannot
  return records. `FileLogger` does not depend on this, because its records are in the
  additional file.
- **A step logger has to be picklable.** Say so in the docstring of `get_step_logger`. A
  logger with an open connection has to open it when it is used for the first time.
- **`get_step_logger` is only called after the `StartRecord` of step 0 was written.** A
  logger for a service needs it to create the run to which the steps belong.

## Done when

With one and several cores, the result from the log is equal to the result of
`minimize`, and only one file is left at the end. After the main process was killed
during the exploration or during local optimizations, the log can be read and contains
the evaluations that were written.

Three small loggers that are defined in the test file give the same records as a
`FileLogger`, with one and several cores:

- one without step loggers,
- one whose step loggers write to the same place, for example a SQLite file,
- one whose step loggers keep their records in memory until they are merged.

This checks that multistart only uses the interface and nothing that is special to
`FileLogger`. In a [prototype](pr-12-how-to-guide.md), loggers for SQLite and MLflow
passed with a stand-in for optimagic.
