(eeplogging)=

# EP-05: Logging

```{eval-rst}
+------------+------------------------------------------------------------------+
| Author     | `Janos Gabler <https://github.com/janosg>`_                      |
+------------+------------------------------------------------------------------+
| Status     | Draft                                                            |
+------------+------------------------------------------------------------------+
| Type       | Standards Track                                                  |
+------------+------------------------------------------------------------------+
| Created    | 2026-12-28                                                       |
+------------+------------------------------------------------------------------+
| Resolution |                                                                  |
+------------+------------------------------------------------------------------+
```

## Abstract

optimagic can save all evaluations of an optimization in a SQLite database. The code for
this is complicated, writing is slow, and a log contains less information than the
history of an `OptimizeResult`. This proposal replaces it:

- **One simple file format.** Evaluations are collected in memory and appended to a file
  every 100 evaluations or every 10 seconds. There is no database and no dependency on
  `sqlalchemy` anymore.
- **Two small abstract base classes**, one for writing and one for reading logs. Each
  has one abstract method and does not know anything about databases.
- **Logs and histories contain the same entries.** They are created and collected in the
  same place. Everything that works with a result also works with a log.
- **An `OptimizeResult` is available at any time**: from the log of a running or
  interrupted optimization, or from the exception if an optimization fails.

There are two options for how closely logging and history collection are merged. Both
are [worked out below](#ep05-options), but the decision is still open.

## Background

Logging was added because optimizations can run for days on a server
([#45](https://github.com/optimagic-dev/optimagic/issues/45),
[#71](https://github.com/optimagic-dev/optimagic/issues/71)). Users wanted to watch them
while they run and not lose everything after a crash. The log was also the only place
where all evaluations were stored.

Since then, optimagic collects a history in memory and returns it with every result. It
is faster, needs no setup, and is used by all plots. A log on disk is only needed if

- the optimization might be interrupted,
- someone wants to look at the results before the optimization is finished, possibly
  from a different process or computer,
- or the history is too large for the memory.

[EP-02](#eeptyping) already proposed a simple `Logger` class with exchangeable
implementations.

## Motivation

**Current situation:** If `logging` is a path, optimagic creates a SQLite database with
three tables: one for the problem, one for the steps of a multistart optimization and
one for all evaluations. Each evaluation is written immediately by the process that did
the evaluation. `SQLiteLogReader` reads the tables.

**Things we want to keep**

- Logging is turned on by passing a path: `logging="my_log.db"`.
- Existing files are not overwritten by accident.
- Logging works for all algorithms, in parallel and with multistart.
- A log can be read while the optimization is running.
- Any type of `params` can be logged.
- When `minimize` returns, the log is complete and does not change anymore. Tools such
  as pytask rely on this
  ([#713](https://github.com/optimagic-dev/optimagic/issues/713)).

**Problems**

- **Too many abstractions:** About 1,500 lines contain generic key-value stores with and
  without updates, table configurations, mixins, registries and one class per table.
  They prepare for many databases, but there is only one.
- **Slow:** Writing one evaluation takes about 0.1 milliseconds, more than evaluating
  many functions.
- **Logs contain less than histories:** The type of an evaluation, the time at which it
  ended and the batch it belongs to are missing. Therefore, history plots need separate
  code for logs, and cost models from [EP-04](#eepbenchmarking) don't work for them.
- **Histories contain less than logs:** Additional information that users return with
  `FunctionValue(value, info=...)`, individual residuals and error messages are only
  stored in the log.
- **No results from logs:** Users can read a history but not an `OptimizeResult`.
- **Function values of exactly zero get lost:** If a function and its derivative are
  separate but evaluated together, a value of `0.0` is saved as `None`. The reader skips
  these evaluations. If there are no others, it raises an error that the log is empty.
- **Some objects change their type:** Dataclasses in `params` and function values are
  read as dictionaries.
- **Extending a log is unreliable:** With `if_database_exists="extend"`, a file contains
  several optimizations. The reader treats them as one multistart optimization, with the
  start parameters of the first and the direction of the last one.
- **SQLite is not made for network drives**, which are common on compute clusters.
  [SQLite advises against them](https://www.sqlite.org/howtocorrupt.html), and the mode
  we use [does not work there at all](https://www.sqlite.org/wal.html).

While preparing this proposal, we found two problems with histories that can be solved
together with logging:

- **`collect_history=False` has no effect.** The history is always collected and
  returned.
- **The complete history is sent to the worker processes with every parallel batch.**
  For a trivial function with 10 parameters, a batch of eight evaluations takes 11
  milliseconds at the start, 0.5 seconds after 10,000 evaluations and 2.5 seconds after
  50,000.

## Design goals

- **Simple code.** The logging code should be easy to read without knowledge about
  databases.
- **Fast by default.** Logging should not be noticeable, even for functions that take
  less than a millisecond.
- **Lose at most a few seconds of finished work** if Python crashes, no matter how slow
  the function is.
- **One way to store and process evaluations.** Whatever works for a history works for a
  log.

**Not part of this proposal**

- Continuing an interrupted optimization exactly where it stopped. We only document
  [how to start again](#ep05-documentation) from the best parameters.
- Reading log files that were written by earlier versions.
- A dashboard.

## Preliminary work

Two parts of [EP-04](#eepbenchmarking) are needed for both proposals. The proposal that
is implemented first includes them:

- [**Complete histories**](#ep04-histories): Entries know their task, start and stop
  time, and which evaluations were submitted together.
- [**One function that creates every `OptimizeResult`**](#ep04-create-result), also for
  unfinished optimizations.

There are three more changes that are useful on their own.

(ep05-algorithms)=

### Histories for all algorithms

We want to write logs where the history is collected: in the process that runs the
optimizer. This only works if all algorithms collect a history. Of the twelve installed
algorithms that can evaluate in parallel or that turn off the history, nine collected
exactly the evaluations that are in the log. The other three have no history:

- `scipy_differential_evolution` and `scipy_brute` get a function for the evaluation of
  whole batches ([#768](https://github.com/optimagic-dev/optimagic/issues/768)).
- `neldermead_parallel` has to use `problem.batch_fun`
  ([#769](https://github.com/optimagic-dev/optimagic/issues/769)). Currently, each
  worker evaluates one point and, depending on the result, a second one. This becomes
  two batches: first all reflection points, then all second points that are needed. The
  evaluated points stay the same.

Afterwards, the option `disable_history` of `mark.minimizer` is removed. The nevergrad
algorithms were not installed for this test, but they already use `problem.batch_fun`.

### Workers don't receive the history

Functions that are evaluated in parallel only get what they need for the evaluation, but
not the history and the logger. The time per batch no longer depends on the length of
the history.

(ep05-batches)=

### Results of parallel evaluations one by one

**Current situation:** A batch evaluator returns a list when all evaluations are done.
Workers write to the log themselves, so evaluations are saved even if a batch is
interrupted.

**Proposal:** Batch evaluators get an optional argument:

```python
def joblib_batch_evaluator(
    func, arguments, *, n_cores, error_handling, unpack_symbol, on_result=None
): ...
```

`on_result(index, result)` is called in the main process as soon as an evaluation is
done. optimagic uses it to log the evaluation. The function still returns a list.

- joblib supports this with `return_as="generator_unordered"`. In a test with 0, 1 and
  20 milliseconds per evaluation, it was as fast as returning a list. The minimal
  version of joblib becomes 1.4.
- Custom batch evaluators without this argument still work. Their evaluations are logged
  when the batch is done.
- This is especially useful for multistart, where the whole exploration phase is one
  batch.

## Entries of a log

A log is a list of records. There are three types:

```python
@dataclass(frozen=True)
class StartRecord:
    step: int
    step_type: Literal["optimization", "multistart", "exploration"]
    problem_info: ProblemInfo
    time: float
    clock: float


@dataclass(frozen=True)
class EvaluationRecord:
    step: int
    number: int
    batch: int
    params: PyTree
    fun: float | None
    task: EvalTask
    start_time: float
    stop_time: float
    info: dict[str, Any] | None = None
    contributions: PyTree | None = None
    error: str | None = None


@dataclass(frozen=True)
class EndRecord:
    step: int
    result: OptimizeResult | None
    error: str | None = None


LogRecord = StartRecord | EvaluationRecord | EndRecord
```

- **`step`** states to which part of an optimization a record belongs. Without
  multistart, there is only step 0. With multistart, step 0 is the whole optimization,
  step 1 the exploration, and each local optimization has its own step.
- **`problem_info`** is the class from EP-04. It contains everything that is known when
  the optimization starts, for example the direction and the start parameters. For
  multistart, it also contains the planned number of optimizations.
- **`time` and `clock`** are the date and the value of the clock that measures durations
  at the same moment. With them, the time of an evaluation can be converted to a date.
- **`number`** is the position of an evaluation in the history. Parallel evaluations can
  arrive in a different order.
- **`result`** is the final result without the history, because the evaluations are
  already in the log. If one of its fields cannot be saved, the field is set to `None`
  and there is a warning.

`EvaluationRecord` replaces the two classes `HistoryEntry` and `IterationState`.

**Additional information:** `info` and `error` are always part of the history, with or
without a log. Users only return `info` if they want to use it. `contributions` are the
residuals of a least-squares function or the likelihood contributions. They can be
large: with 10,000 residuals and 5,000 evaluations, they need 400 megabytes. They are
only stored with `store_contributions=True`. Failed evaluations are the ones with an
`error`.

## Writing logs

### Interface

`logging` can be `None`, a path, or a `Logger`:

```python
om.minimize(..., logging="my_log.db")

om.minimize(
    ...,
    logging=om.FileLogger(
        "my_log.db",
        if_exists="replace",
        write_every=100,
        write_after_seconds=10,
        store_contributions=False,
    ),
)
```

- **`if_exists`** is `"raise"` (the default) or `"replace"`. The option `"extend"` is
  removed. A log contains one optimization, which can be a multistart optimization.
- A path is the same as `om.FileLogger(path)`. The extension of the file does not
  matter.

### When records are written

New evaluations are kept in memory. All of them are written when a new evaluation
arrives and at least one of the following is true:

- there are 100 unwritten evaluations (`write_every`),
- the last time something was written is more than 10 seconds ago
  (`write_after_seconds`).

They are also written when a step starts or ends and when an error occurs, including an
interruption with `Ctrl+C`.

The second rule is needed for slow functions. If an evaluation takes a minute, the first
rule alone could lose more than 1.5 hours of work. With both rules, each of these
evaluations is written immediately. For fast functions, all unwritten evaluations were
done within ten seconds. There is no thread that writes in the background.

`write_every=1` writes every evaluation immediately.

### File format

Each time, all new records are written as one block with `cloudpickle` and appended to
the file. The first block contains the version of the file format, of optimagic and of
Python.

The following table shows the time per evaluation for 1,000 evaluations with 10
parameters on a laptop:

| **Format**                                           | **Write every evaluation** | **Write every 100 evaluations** |
| ---------------------------------------------------- | -------------------------- | ------------------------------- |
| SQLite with `sqlalchemy` (now)                       | 94 microseconds            | not possible                    |
| SQLite with `sqlite3` from Python's standard library | 33 microseconds            | 4 microseconds                  |
| File with blocks (proposal)                          | 17 microseconds            | 4 microseconds                  |

- **Crash of Python:** Everything that was written before stays readable. If the last
  block is incomplete, it is ignored. We tested this by cutting a small file at every
  possible position: all complete blocks could be read each time.
- **Crash of the computer:** The operating system might not have saved the last seconds
  yet. This is the same as now with the default `fast_logging=True`.
- **Errors while writing**, for example because the disk is full, don't stop the
  optimization. There is one warning, an incomplete block is removed from the end of the
  file, and the records are kept in memory until the next attempt.
- **Objects that cannot be saved:** If this happens for `info`, the evaluations are
  written without it and there is one warning.
- **Security:** As with all pickle files, users should only open logs they trust. This
  is also the case for the current logs.
- **Size:** In a simplified test, 100,000 evaluations with 10 parameters needed 14
  megabytes and could be read in 0.1 seconds.

(ep05-parallel)=

### Parallel optimizations

Only one process writes to a file. This makes locks unnecessary and also works on
network drives. There are three situations:

- **Parallel evaluations:** Workers return the evaluation, and the main process logs it.
- **Exploration phase of multistart:** Same as above.
- **Local optimizations of multistart:** Whole optimizations run in the workers. An
  optimizer decides about the next point after it has seen the last value. The points
  are not known in advance and `batch_fun` cannot be used.

In the last case, each local optimization writes to its own file next to the log, for
example `my_log.db.step-3`. When it is done, the main process appends this file to the
log and deletes it. In the end, there is one file.

If the optimization crashes, some of the additional files are left over. The reader
handles this automatically:

- It first reads the additional files and then the log.
- If there is an additional file for a step, records of this step in the log are
  ignored. They could be incomplete, if the crash happened while the file was appended.

Additional files are only deleted after they were appended. Therefore, reading is also
correct while the optimization is running. `if_exists="raise"` and `"replace"` also
consider left over files.

**Threads:** `FileLogger` uses a lock, so evaluations can be added by several threads of
the same process. The history uses the same lock.

### The abstract base class

```python
class Logger(ABC):
    @abstractmethod
    def write(self, records: Sequence[LogRecord]) -> None:
        """Store new records."""

    def close(self) -> None:
        """Write everything that is still in memory and release resources."""

    def get_step_logger(self, step: int) -> Logger | None:
        """Return a logger that a worker uses for one local optimization."""

    def merge_step_logger(self, step_logger: Logger) -> None:
        """Add the records of a local optimization after it is done."""
```

Only `write` has to be implemented. By default, `get_step_logger` returns `None`. Then
the records of a local optimization are kept in the worker, returned with its result,
and written by the main process. `FileLogger` implements all four methods, because
records of long local optimizations have to be saved earlier.

Here is a custom logger that shows the progress:

```python
class PrintLogger(om.Logger):
    def write(self, records):
        for rec in records:
            if isinstance(rec, om.EvaluationRecord):
                print(f"{rec.step=}, {rec.number=}, {rec.fun=}")
```

There are no registries. `minimize` uses the logger it gets.

## Reading logs

### Interface

```python
class LogReader(ABC):
    @abstractmethod
    def read_records(self) -> list[LogRecord]: ...

    def read_optimize_result(self) -> OptimizeResult: ...
```

`read_optimize_result` is implemented in the base class and works for all logs:

```python
res = om.FileLogReader("my_log.db").read_optimize_result()
```

The `OptimizeResult` contains everything that could be read from a log before: the start
parameters, the history, and the local optimizations and exploration of a multistart
optimization. Therefore, no other methods are needed. History plots still accept the
path to a log. They read the result and then use the same code as for all other results.

`res.logger` still contains a reader if a log was written.

(ep05-unfinished)=

### Finished and unfinished optimizations

`read_optimize_result` uses the function `create_optimize_result` from EP-04 for each
step:

| **Situation**                          | **Result**                                                                                          |
| -------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Finished                               | same as the result of `minimize` or `maximize`                                                      |
| Not finished                           | best parameters so far, `finished=False`, `success=False`                                           |
| Multistart, during exploration         | best parameters of the exploration, no local optimizations                                          |
| Multistart, during local optimizations | best parameters of all steps; `multistart_info` has all finished and unfinished local optimizations |
| No evaluations yet                     | error that explains the situation                                                                   |

The reader cannot distinguish between an optimization that is still running and one that
crashed. The message of the result states both possibilities and the time of the last
evaluation.

**Exploration:** The points of the exploration are filtered and sorted by one function
that is used by multistart and by the reader. `run_explorations` returns an
`ExplorationResult` with parameters, function values and history. The direction is part
of the log and is no longer an argument for reading it.

### Results after errors and interruptions

`minimize` and `maximize` still raise an error if an optimization fails or is stopped
with `Ctrl+C`. In addition, the exception has the attribute `optimize_result`, with or
without a log:

```python
try:
    res = om.minimize(...)
except KeyboardInterrupt as err:
    res = err.optimize_result
```

In a notebook, the result is available as `sys.last_exc.optimize_result` in the next
cell. The error message mentions this and, if there is one, the path of the log.

- We tested 15 algorithms from ten packages, many of them written in C or Fortran. In
  all cases, an interruption during a function evaluation reached the user.
- The attribute is missing if the error occurred before the optimization started or if
  no history is collected.
- If local optimizations run in parallel, the ones that are still running are missing in
  the result, because their evaluations are in the workers. They are available if there
  is a log file.

(ep05-options)=

## Two options for logs and histories

Everything described so far is the same for both options: the records, the file format,
where records are created, reading, and results of unfinished optimizations. The options
differ in who stores the evaluations that belong to a history.

### Option A: Same entries, separate storage

Each evaluation creates one record. It goes to the history, which keeps it in memory,
and to the logger, which writes it to a file.

```python
# in InternalOptimizationProblem
def _add_evaluations(self, records):
    if self._history is not None:
        self._history.add(records)
    if self._logger is not None:
        self._logger.write(records)
```

- `Logger` and `LogReader` are independent classes, as shown above.
- `History` works as now and always has its own data. A history from a log is a normal
  `History` that is created from the records.
- `collect_history=False` is made to work. Then `res.history` is `None`. If there is a
  log, the history can be read from there.
- Options for the history need their own place, for example
  `collect_history=om.HistoryOptions(store_contributions=True)`.

### Option B: Loggers store the history

There is always a logger. Where it stores the records is its own business. `History` has
no data but gets it from the logger when needed.

```python
class Logger(LogReader):
    @abstractmethod
    def write(self, records: Sequence[LogRecord]) -> None: ...

    # inherited from LogReader:
    # read_records (abstract) and read_optimize_result


class MemoryLogger(Logger): ...


class FileLogger(MemoryLogger): ...


class History:
    def __init__(self, logger: LogReader, step: int = 0): ...

    @property
    def fun(self) -> list[float | None]: ...
```

- `logging=None` means `MemoryLogger()`. This is what we call history collection now.
- `FileLogger` also keeps the records in memory by default. With `keep_in_memory=False`,
  they are only in the file and are read when someone accesses the history. For the
  user, both look the same.
- `History` keeps all its methods, such as `fun_data` and `params_data`. It is a view on
  the records of one step.
- All options have one place: the logger. An example is
  `logging=om.MemoryLogger(store_contributions=True)`. `run_benchmark` can use
  `MemoryLogger(store_params=False)` for the option it needs in EP-04.
- `collect_history` is removed. It currently has no effect. For the rare case that
  nothing should be stored, there is `om.NoLogger()`.
- Custom loggers that only write, like the one above, inherit from `MemoryLogger`
  instead of `Logger`, and call `super().write(records)`.

If a result is saved with `to_pickle` or sent to another process, the records are saved
with it. If the records are only in a file that was moved or deleted, accessing the
history raises an error with the path of the file.

### Comparison

|                                               | **Option A: separate storage**                                 | **Option B: loggers store the history**                                 |
| --------------------------------------------- | -------------------------------------------------------------- | ----------------------------------------------------------------------- |
| **Concepts for users**                        | history and logging                                            | logging, in memory by default                                           |
| **Arguments of `minimize`**                   | `collect_history` and `logging`                                | `logging`                                                               |
| **Options such as `store_contributions`**     | needed for history and logger                                  | only in the logger                                                      |
| **Histories that are larger than the memory** | `res.history` is `None`; users have to read the log themselves | `res.history` works, but loads the records when it is used              |
| **Custom loggers**                            | only have to write                                             | must also be able to return the records, or inherit from `MemoryLogger` |
| **Dependence on files**                       | a result never depends on a file                               | a result depends on the file with `keep_in_memory=False`                |
| **Errors in a custom logger**                 | the history is not affected                                    | can also damage the history                                             |
| **Changes in existing code**                  | small; `History` gets a new method                             | larger; `History` is rewritten and is always needed, even without a log |
| **Code in the end**                           | two places that store records                                  | one place                                                               |

**Recommendation:** Option B. It has fewer concepts, only one place for options, and
solves the case of very large histories. Its main risk, a result that depends on a file,
only exists if users ask for it. Its other disadvantage is the larger change in
`History`. This is limited because EP-04 changes the same class anyway.

Option A is better if we expect many custom loggers that send data somewhere else, or if
we want to change as little as possible before version `0.6.0`.

The choice does not affect most pull requests. It has to be made before
[number 7](#ep05-pr-options).

## Alternatives we considered

- **SQLite with Python's own `sqlite3` module:** This would also remove `sqlalchemy`,
  and SQLite allows several processes to write to one file. After the change described
  [above](#ep05-parallel), this is not needed anymore. The file format is simpler, at
  least as fast, and works on network drives.
- **All processes append to one file:** In a test with eight processes on one laptop, no
  block was damaged. On network drives this is not guaranteed. Optuna stores its results
  in such a file, but needs
  [locks and warns about using it from several computers](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/011_journal_storage.html).
- **A folder with one file per local optimization:** This would make the code slightly
  simpler. For users, one file is easier to handle, for example as output of a pytask
  task.
- **Local optimizations in threads of the main process:** Each optimizer runs in a
  thread and sends its evaluations to a pool of processes. Then only one process would
  ever write. We tested this with nine algorithms and four optimizations, and got the
  same results as without threads. However, it was 14 times slower for a trivial
  function, all algorithms would have to work with threads, and custom batch evaluators
  would need a new interface.
- **A text format such as JSON:** It would be readable by other programs, but cannot
  store arbitrary `params`. For benchmark results, EP-04 has a stable format.

(ep05-documentation)=

## Documentation

The how-to guide on logging is rewritten and covers

- when a log is useful and when the history is enough,

- how to turn on logging and what is lost after a crash,

- how to look at an optimization that is still running, including plots,

- how to get the result of an interrupted optimization,

- how to start again from the best parameters:

  ```python
  old = om.FileLogReader("my_log.db").read_optimize_result()
  res = om.minimize(fun, old.params, algorithm, logging="my_log_2.db")
  ```

- that this is not the same as continuing the old optimization, because optimizers lose
  what they have learned about the function,

- how to write a custom logger.

## Breaking changes

All of these changes are made before version `0.6.0`. Removed names raise an error that
shows the new code.

| **Before**                                             | **After**                                            |
| ------------------------------------------------------ | ---------------------------------------------------- |
| `logging="my_log.db"` creates a SQLite database        | same call, new file format                           |
| `SQLiteLogOptions(path, if_database_exists="replace")` | `FileLogger(path, if_exists="replace")`              |
| `if_database_exists="extend"`, `ExistenceStrategy`     | removed; use one file per optimization               |
| `fast_logging`                                         | removed; use `write_every` and `write_after_seconds` |
| `SQLiteLogReader(path)`                                | `FileLogReader(path)`                                |
| `reader.read_history()`                                | `reader.read_optimize_result().history`              |
| `reader.read_multistart_history(direction)`            | `reader.read_optimize_result().multistart_info`      |
| `reader.read_start_params()`                           | `reader.read_optimize_result().start_params`         |
| `reader.read_iteration(i)`                             | `reader.read_records()`, or entry `i` of the history |
| `reader.problem_df`                                    | removed; the information is part of the result       |
| `collect_history=False` has no effect                  | option A: works; option B: argument removed          |
| `disable_history` in `mark.minimizer`                  | removed; all algorithms collect a history            |

If someone opens a log from an earlier version, the error message explains that it can
only be read with a version before `0.6.0`.

## Open questions

1. **Do we choose option A or B?** See [above](#ep05-options).
1. **Are 100 evaluations and 10 seconds good defaults?** With 10 seconds, someone who
   watches a running optimization sees slightly old data.
1. **Should `run_benchmark` be able to write logs?** A long benchmark run could then be
   watched and would not be lost after a crash. It needs one file per run and a way to
   collect them.
1. **Do we need additional files if multistart runs on one core?** The proposal always
   uses them, so that there is only one case in the code.

(ep05-plan)=

## Plan for pull requests

The [rules for all pull requests](#ep04-plan) from EP-04 also apply here. The names in
the list of files are relative to `src/optimagic`.

**Overview**

| **No.** | **Pull request**                              | **Needs** | **Before 0.6.0** |
| ------- | --------------------------------------------- | --------- | ---------------- |
| 1       | Workers don't receive the history             |           | no               |
| 2       | Histories for all algorithms                  |           | yes              |
| 3       | Complete histories                            |           | yes              |
| 4       | One function for every `OptimizeResult`       |           | yes              |
| 5       | Results of parallel evaluations one by one    | 1         | yes              |
| 6       | Records, `FileLogger` and `FileLogReader`     | 3, 4      | yes              |
| 7       | Connect loggers and histories (option A or B) | 2, 5, 6   | yes              |
| 8       | Multistart                                    | 7         | yes              |
| 9       | Plots with logs                               | 8         | yes              |
| 10      | Switch to the new logger, remove the old code | 9         | yes              |
| 11      | Results after errors and interruptions        | 8         | no               |
| 12      | How-to guide                                  | 10, 11    | no               |

Numbers 1 to 4 can start immediately. They are the same as numbers 26, 4, 7 and 8 of
[EP-04](#ep04-plan) and are only done once. Until number 10 is merged, a path as
`logging` still creates a SQLite database, and the new logger is only used if someone
passes a `FileLogger`. This way, the main branch always works.

### 1. Workers don't receive the history

- **Needs:** nothing.
- **Changes:** Evaluate batches with a copy of the problem that has an empty history.
  The old logger stays in the copy until number 10.
- **Files:** `optimization/internal_optimization_problem.py`.
- **Done when:** A test checks that the size of the pickled function does not depend on
  the length of the history.

### 2. Histories for all algorithms

- **Needs:** nothing.
- **Changes:** Change the three algorithms as described [above](#ep05-algorithms), and
  remove `disable_history`.
- **Files:** `optimizers/scipy_optimizers.py`, `optimizers/neldermead.py`, `mark.py`,
  `optimization/algorithm.py`.
- **Done when:** `neldermead_parallel` returns the same results as before on several
  problems, with one and with several cores. A test with all algorithms, including the
  nevergrad algorithms, checks that the number of entries in the history is equal to the
  number of evaluations.

### 3. Complete histories

- See number 7 of EP-04.

### 4. One function for every `OptimizeResult`

- See number 8 of EP-04.

### 5. Results of parallel evaluations one by one

- **Needs:** 1.
- **Changes:** Add `on_result` to all batch evaluators and to the protocol, as described
  [above](#ep05-batches). Increase the minimal version of joblib to 1.4.
- **Files:** `batch_evaluators.py`, `typing.py`,
  `optimization/internal_optimization_problem.py`, `pyproject.toml`,
  `docs/source/reference/batch_evaluators.md`.
- **Done when:** For each batch evaluator, a test checks that `on_result` is called
  before the batch is done, that the returned list has the right order, and what happens
  if an evaluation raises an error. A custom batch evaluator without `on_result` still
  works.

### 6. Records, `FileLogger` and `FileLogReader`

- **Needs:** 3, 4.

- **Changes:** Add the three types of records, the two base classes, `FileLogger` with
  the rules for writing and additional files, and `FileLogReader` with
  `read_optimize_result`. They are not used by `minimize` yet.

- **Files:** new modules `logging/records.py`, `logging/file_logger.py` and
  `logging/log_reader.py`.

- **Done when:** Tests create records by hand and cover

  - all [situations of finished and unfinished optimizations](#ep05-unfinished), for
    `minimize` and `maximize`,
  - a file that is cut at every possible position,
  - a process that is killed while it writes,
  - left over additional files, also if they were already partly appended,
  - reading while another process writes,
  - the two rules for writing, with an artificial clock,
  - objects that cannot be pickled and errors while writing,
  - function values of exactly zero, and `params` that are dataclasses, which have the
    same type after reading,
  - several threads that write at the same time.

(ep05-pr-options)=

### 7. Connect loggers and histories

- **Needs:** 2, 5, 6 and the decision between [option A and B](#ep05-options).
- **Changes:** `EvaluationRecord` replaces `HistoryEntry` and contains `info`,
  `contributions` and `error`. The history and the new logger get all records in one
  place. `minimize` and `maximize` accept a `Logger`. Together with multistart, a new
  logger raises a `NotImplementedError` until number 8.
  - Option A: `collect_history=False` works; add `HistoryOptions`.
  - Option B: add `MemoryLogger` and `NoLogger`; `History` reads from a logger; remove
    `collect_history`.
- **Files:** `optimization/internal_optimization_problem.py`, `optimization/history.py`,
  `optimization/algorithm.py`, `optimization/optimize.py`,
  `optimization/create_optimization_problem.py`, `optimization/process_results.py`.
- **Done when:** For all algorithms, the result from the log is equal to the result of
  `minimize`, including the history. One test uses separate functions for `fun` and
  `jac` and reaches a function value of exactly zero. A measurement in the pull request
  shows that collecting a history did not become noticeably slower.

### 8. Multistart

- **Needs:** 7.
- **Changes:** Each step has its own records. Local optimizations use the loggers from
  `get_step_logger`. `run_explorations` returns an `ExplorationResult`.
- **Files:** `optimization/multistart.py`, `optimization/process_results.py`,
  `logging/file_logger.py`.
- **Done when:** With one and several cores, the result from the log is equal to the
  result of `minimize`, and only one file is left at the end. After the main process was
  killed during the exploration or during local optimizations, the log can be read and
  contains the evaluations that were written.

### 9. Plots with logs

- **Needs:** 8.
- **Changes:** History plots read an `OptimizeResult` from a new log and then use the
  same code as for results. Old logs are supported until number 10.
- **Files:** `visualization/history_plots.py`.
- **Done when:** All history plots look the same for a result and for its log, also for
  multistart. If the cost models from EP-04 are already available, they work with logs.

### 10. Switch to the new logger, remove the old code

- **Needs:** 9. It should be merged after
  [#743](https://github.com/optimagic-dev/optimagic/pull/743), which removes deprecated
  code for logging.
- **Changes:** A path creates a `FileLogger`. Remove the old classes, the code for old
  logs in the plots, and the dependency on `sqlalchemy`. Removed names raise an error
  with the new code. Update the reference and add a note to the section on logging in
  [EP-02](#eeptyping).
- **Files:** `logging/`, `optimization/optimization_logging.py`,
  `optimization/create_optimization_problem.py`, `visualization/history_plots.py`,
  `pyproject.toml`, `docs/source/reference/index.md`, `CHANGES.md`.
- **Done when:** `sqlalchemy` does not appear in the code or in the environments.
  `estimate_ml` and `estimate_msm` work with a log. Tests cover the errors for all
  removed names and for an old log file. The content of the file does not change after
  `minimize` has returned.

### 11. Results after errors and interruptions

- **Needs:** 8.
- **Changes:** Add the attribute `optimize_result` and the note to exceptions.
- **Files:** `optimization/optimize.py`, `optimization/multistart.py`.
- **Done when:** Tests cover errors and `KeyboardInterrupt` in the function and in the
  derivative, with and without multistart, and with and without a log. The interruption
  is tested for at least one algorithm of each optional package.

### 12. How-to guide

- **Needs:** 10, 11.
- **Changes:** Rewrite the guide as described in the section on
  [documentation](#ep05-documentation).
- **Files:** `docs/source/how_to/how_to_logging.ipynb`,
  `docs/source/how_to/how_to_criterion_function.ipynb`,
  `docs/source/explanation/internal_optimizers.md`.
- **Done when:** All points are covered and the notebook runs without errors.

## References

- joblib,
  [documentation of `Parallel`](https://joblib.readthedocs.io/en/stable/generated/joblib.Parallel.html)
- Optuna,
  [storage in a journal file](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/011_journal_storage.html)
- SQLite, [How to corrupt a database file](https://www.sqlite.org/howtocorrupt.html) and
  [Write-ahead logging](https://www.sqlite.org/wal.html)
- Issues on logging: [#45](https://github.com/optimagic-dev/optimagic/issues/45),
  [#71](https://github.com/optimagic-dev/optimagic/issues/71),
  [#108](https://github.com/optimagic-dev/optimagic/issues/108),
  [#317](https://github.com/optimagic-dev/optimagic/issues/317),
  [#713](https://github.com/optimagic-dev/optimagic/issues/713). The current code was
  added in [#519](https://github.com/optimagic-dev/optimagic/pull/519).
