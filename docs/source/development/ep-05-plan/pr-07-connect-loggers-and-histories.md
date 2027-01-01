# 7. Connect loggers and histories

**Needs:** [2](../ep-04-plan/pr-04-histories-for-all-algorithms.md),
[5](pr-05-results-one-by-one.md), [6](pr-06-records-and-file-logger.md) and the decision
between [option A and B](#ep05-options).

## Changes

`EvaluationRecord` replaces `HistoryEntry` and contains `info`, `contributions` and
`error`. The history and the new logger get all records in one place. `minimize` and
`maximize` accept a `Logger`. Together with multistart, a new logger raises a
`NotImplementedError` until [number 8](pr-08-multistart.md).

- Option A: `collect_history=False` works; add `HistoryOptions`.
- Option B: add `MemoryLogger` and `NoLogger`; `History` reads from a logger; deprecate
  `collect_history`.
- Both options get `store_params=False`. The records then have `params=None`, and
  `history.params` raises an error that names the option. `info` is still stored.
  [Number 11 of EP-04](../ep-04-plan/pr-11-benchmark-results.md) needs this and `info`
  in the history, so this pull request is merged before it.

## Files

`optimization/internal_optimization_problem.py`, `optimization/history.py`,
`optimization/algorithm.py`, `optimization/optimize.py`,
`optimization/create_optimization_problem.py`, `optimization/process_results.py`.

## Be careful

- Compare complete histories in the tests, including `batches` and `overhead`. Function
  values and parameters can be correct although the information for cost models is lost.

## Done when

With `store_params=False`, a history has no parameters, all other fields are the same as
with them, and `info` of every evaluation can be read. Cost models and `criterion_plot`
work with such a history.

For all algorithms, the result from the log is equal to the result of `minimize`,
including the history. One test uses separate functions for `fun` and `jac` and reaches
a function value of exactly zero. A measurement in the pull request shows that
collecting a history did not become noticeably slower.
