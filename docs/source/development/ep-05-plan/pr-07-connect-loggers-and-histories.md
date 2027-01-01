# 7. Loggers store the history

**Needs:** [2](../ep-04-plan/pr-04-histories-for-all-algorithms.md),
[5](pr-05-results-one-by-one.md), [6](pr-06-records-and-file-logger.md).

## Changes

[Rows](#ep05-tuples) replace `HistoryEntry` and `IterationState`. Each evaluation
creates one row and appends it to a list. A row contains `info`, `contributions` and
`error`. A logger gets the new rows when one of its [rules](#ep05-rules) applies.
`minimize` and `maximize` accept a `Logger`. Together with multistart, a new logger
raises a `NotImplementedError` until [number 8](pr-08-multistart.md).

[Loggers store the history](#ep05-loggers):

- **Add `MemoryLogger` and `NoLogger`.** `logging=None` creates a `MemoryLogger`. Until
  [number 10](pr-10-switch-to-new-logger.md), a path still creates a SQLite database
  next to it.
- **`History` reads the rows of one step from a logger** and has no data of its own. It
  keeps all attributes and methods.
- **`History(direction, params, fun, ...)` with lists still works.** It shows a
  `FutureWarning` and converts the lists to rows in a `MemoryLogger`.
- **`collect_history` is deprecated.** It is accepted and ignored, as it is now.
- **`FileLogger` gets `keep_in_memory`.** With `False`, it removes rows after they were
  written and reads them from the file when the history is used.
- **`MemoryLogger` gets `store_params` and `store_contributions`.** With
  `store_params=False`, the rows have `params=None`, and `history.params` raises an
  error that names the option. `info` is still stored.
  [Number 11 of EP-04](../ep-04-plan/pr-11-benchmark-results.md) needs this and `info`
  in the history, so this pull request is merged before it.

## Files

`optimization/internal_optimization_problem.py`, `optimization/history.py`,
`optimization/algorithm.py`, `optimization/optimize.py`,
`optimization/create_optimization_problem.py`, `optimization/process_results.py`, a new
module for `MemoryLogger` and `NoLogger` in `logging/`.

## Background

The goal is that collecting a history costs about as much as in estimagic 0.4.0, see the
[EP](#ep05-tuples). This is a sketch of everything that is done for the history and the
logger per evaluation. In a prototype, it took 0.16 microseconds:

```python
# in fun, jac and fun_and_jac of InternalOptimizationProblem
start = perf_counter()
...  # convert the parameters and evaluate the function
stop = perf_counter()
rows = self._rows
rows.append(
    (
        params,
        value,
        EvalTask.FUN,
        start,
        stop,
        start - self._returned,  # overhead
        0.0,  # time for constraints
        None,  # number
        None,  # batch
        None,  # info
        None,  # contributions
        None,  # error
    )
)
if stop >= self._write_at or len(rows) >= self._write_at_number:
    self._pass_new_rows_to_logger(stop)
self._returned = perf_counter()
```

Without a logger, `_write_at` and `_write_at_number` are infinite.

**Numbers from the prototype**, in microseconds per evaluation on the laptop on which
`main` needs 1.14:

| **What is done**                                                | **Microseconds** |
| --------------------------------------------------------------- | ---------------- |
| three readings of the clock, one tuple, one `append`            | 0.16             |
| the same with two readings of the clock                         | 0.14             |
| checking the two rules                                          | + 0.04           |
| a lock around the `append`                                      | + 0.05           |
| calling a method of a logger with the row                       | + 0.16           |
| a `NamedTuple` instead of a tuple                               | + 0.25           |
| a dataclass with `slots=True` that is not frozen                | + 0.08           |
| a frozen dataclass with 13 fields                               | + 0.6            |
| one list per field instead of one tuple (not safe with threads) | + 0.0            |
| arrays from the module `array` for the numbers                  | + 0.07           |

One call of `problem.fun(x)` of `SphereExampleInternalOptimizationProblem` took 2.5
microseconds on `main` on the same laptop.

## Be careful

- Compare complete histories in the tests, including `batches` and `overhead`. Function
  values and parameters can be correct although the information for cost models is lost.
- **Nothing else is done per evaluation.** Between the stop time and the return to the
  optimizer, there is one tuple, one `append` and one comparison. Do not call a method
  of the history or the logger, do not use a lock, and do not create a dataclass.
- **No `dataclasses.replace`.** `_evaluate_jac` and `_evaluate_fun_and_jac` currently
  change the task of an entry with `replace`. Create the row with the right task.
- **Workers return rows.** The main process adds the number and the batch when a result
  arrives, because results of a parallel batch arrive in any order. All other rows have
  `None` for both, see [number 6](pr-06-records-and-file-logger.md).
- **Lists of `History` are created when they are used.** Examples are `history.fun` and
  `history.batches`. Keep them only as long as the number of rows has not changed.
- **Three readings of the clock are enough:** at the start, at the stop and when the
  result is returned to the optimizer. With two readings, the stop time is also used as
  the time of the return, unless a callback or the logger was called in between. This is
  optional. It increases the stored overhead by about 0.05 microseconds per evaluation.
- **`MemoryLogger` is not called for each evaluation.** It gets the rows of a step when
  the step ends or fails.
- **Rows that are not needed anymore** can be removed from the list with
  `keep_in_memory=False`. Do this inside the lock and never replace the list, see
  [number 6](pr-06-records-and-file-logger.md).
- **`store_params` and `store_contributions` are applied when a row is created**, not by
  the logger. Read them from the logger once before the optimization starts. A custom
  logger that does not have them stores parameters and no contributions.
- **A result is saved with its records.** After `to_pickle` and `read_pickle`, and after
  a result was sent to another process, the history is the same. With
  `keep_in_memory=False`, only the path is saved.
- **With `NoLogger`, `res.history` is `None`.** The type of `OptimizeResult.history`
  already allows this. Plots already raise an error for a result without history. Change
  its message, which recommends `collect_history=True`.
- **Separate storage was not chosen.** The EP describes it as an
  [alternative](#ep05-separate-storage). Do not add `HistoryOptions`, and do not make
  `collect_history=False` work.

## Done when

With `store_params=False`, a history has no parameters, all other fields are the same as
with them, and `info` of every evaluation can be read. Cost models and `criterion_plot`
work with such a history.

For all algorithms, the result from the log is equal to the result of `minimize`,
including the history. One test uses separate functions for `fun` and `jac` and reaches
a function value of exactly zero. Several threads that call `problem.fun` at the same
time produce a history with all evaluations.

Tests for the connection of loggers and histories cover that

- `logging=None` gives the same history as a `FileLogger`,
- the history of a result is the same after `to_pickle` and `read_pickle`,
- `FileLogger(keep_in_memory=False)` gives the same history as the default, and an error
  with the path after the file was deleted,
- `collect_history` shows a `FutureWarning` and changes nothing,
- `NoLogger` gives a result without history,
- a `History` that is created from lists shows a `FutureWarning` and has the same
  attributes as before.

A measurement in the pull request shows the time per evaluation on `main` and on the
branch:

- **Without a log:** one call of `problem.fun(x)` of
  `SphereExampleInternalOptimizationProblem`, best of five runs with 200,000 calls. The
  goal is that the branch is at least 0.8 microseconds faster than `main`.
- **With a `FileLogger`:** the same call. The goal is that the log adds at most one
  microsecond.

Both numbers are proposals. If they cannot be reached, say so in the pull request and
update the [EP](#eeplogging).
