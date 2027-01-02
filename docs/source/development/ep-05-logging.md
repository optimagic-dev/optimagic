(eeplogging)=

# EP-05: Unified histories and logging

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

optimagic stores the evaluations of an optimization in two separate systems: a history
in memory, which is part of every `OptimizeResult`, and an optional log in a SQLite
database. Each has its own code, its own content and its own interface. This proposal
turns them into one system:

- **Histories and logs become one.** Every optimization has a logger that stores its
  evaluations. By default, it keeps them in memory, which is what we call history
  collection today. With `logging="my_log.db"`, it also writes them to a file.
  `res.history` reads from the logger in both cases, and everything that works with a
  result also works with a log file.
- **One simple file format.** Evaluations are appended to a file every 100 evaluations
  or every 10 seconds. There is no database and no dependency on `sqlalchemy` anymore.
- **Two small abstract base classes**, one for reading and one for writing. They don't
  know anything about databases, and a custom logger needs two methods. As a test, we
  wrote loggers for [SQLite and MLflow](#ep05-generality) against them.
- **Almost no time per evaluation.** Collecting a history takes 0.16 instead of 1.1
  microseconds, and writing a log adds about one microsecond instead of 94.
- **An `OptimizeResult` is available at any time**: from the log of a running or
  interrupted optimization, or from the exception if an optimization fails.

Some preliminary work is shared with [EP-04](#eepbenchmarking). A
[separate plan](ep-05-plan/plan.md) divides the work into twelve pull requests. All
[breaking changes](#ep05-compatibility) are made before version `0.6.0`.

The records and the section in which [histories and logs become one](#ep05-loggers) come
first. Log files, custom loggers, reading logs and results after errors follow. The
design in which histories and logs stay separate is described under the
[alternatives](#ep05-separate-storage).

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

The history is not built on the log. Both are filled separately for each evaluation, so
optimagic has two systems that store the same evaluations.

[EP-02](#eeptyping) already proposed a simple `Logger` class with exchangeable
implementations.

(ep05-motivation)=

## Motivation

**Current situation:** optimagic has two systems that store the evaluations of an
optimization:

|                            | **History**                      | **Log**                                    |
| -------------------------- | -------------------------------- | ------------------------------------------ |
| **Argument of `minimize`** | `collect_history`, on by default | `logging`, off by default                  |
| **Stored in**              | six lists in a `History` object  | a SQLite database with three tables        |
| **Read with**              | `res.history`                    | `SQLiteLogReader`, with methods of its own |

The three tables are one for the problem, one for the steps of a multistart optimization
and one for all evaluations. Each evaluation is written immediately by the process that
did the evaluation.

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

The main problem is that two systems store the same evaluations in different ways:

- **Everything exists twice:** Each system has its own argument of `minimize`, its own
  storage, its own classes and its own way to read the evaluations.
- **Logs contain less than histories:** The type of an evaluation, the time at which it
  ended and the batch it belongs to are missing. Therefore, history plots need separate
  code for logs, and cost models from [EP-04](#eepbenchmarking) don't work for them.
- **Histories contain less than logs:** Additional information that users return with
  `FunctionValue(value, info=...)`, individual residuals and error messages are only
  stored in the log.
- **No results from logs:** Users can read a history but not an `OptimizeResult`.

The log has problems of its own:

- **Too many abstractions:** About 1,500 lines contain generic key-value stores with and
  without updates, table configurations, mixins, registries and one class per table.
  They prepare for many databases, but there is only one.
- **Slow:** Writing one evaluation takes about 0.1 milliseconds, more than evaluating
  many functions.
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

The history has three problems that we found while preparing this proposal:

- **Collecting a history became ten times slower.** In estimagic 0.4.0, it took 0.1
  microseconds per evaluation. Now it takes 1.1. Half of this is an entry for the log
  that is created even if there is no log.
- **`collect_history=False` has no effect.** The history is always collected and
  returned.
- **The complete history is sent to the worker processes with every parallel batch.**
  For a trivial function with 10 parameters, a batch of eight evaluations takes 11
  milliseconds at the start, 0.5 seconds after 10,000 evaluations and 2.5 seconds after
  50,000.

## Design goals

- **One system for histories and logs.** There is one format for evaluations and one
  piece of code that collects them. Whatever works for a history works for a log.
- **Simple code.** The logging code should be easy to read without knowledge about
  databases.
- **As little time per evaluation as possible.** The reference is estimagic 0.4.0. It
  stored one small dictionary per evaluation, which took 0.1 microseconds. Collecting a
  history should cost about the same, although an entry contains more now. Writing a log
  should add about one microsecond. Then neither is noticeable, even for functions that
  take only a few microseconds. The two numbers are proposals.
- **Lose at most a few seconds of finished work** if Python crashes, no matter how slow
  the function is.

**Not part of this proposal**

- Continuing an interrupted optimization exactly where it stopped. We only document
  [how to start again](#ep05-documentation) from the best parameters.
- Reading log files that were written by earlier versions.
- A dashboard.

## Preliminary work

Four parts of [EP-04](#eepbenchmarking) are needed for both proposals. The proposal that
is implemented first includes them:

- [**Complete histories**](#ep04-histories): Entries know their task, start and stop
  time, the overhead of the optimizer, and which evaluations were done at the same time.
- [**One function that creates every `OptimizeResult`**](#ep04-create-result), also for
  unfinished optimizations.
- [**Workers don't receive the history**](#ep04-parallel): Functions that are evaluated
  in parallel only get what they need for the evaluation, but not the history and the
  logger. The time per batch no longer depends on the length of the history.
- **Histories for all algorithms**, see [below](#ep05-algorithms).

One more change is only needed for this proposal:
[results of parallel evaluations one by one](#ep05-batches).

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

Afterwards, the option `disable_history` of `mark.minimizer` is deprecated. The
nevergrad algorithms were not installed for this test, but they already use
`problem.batch_fun`.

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

(ep05-records)=

## Records

**Current situation:** optimagic creates two objects for each evaluation. A
`HistoryEntry` for the history contains the parameters, the function value, the type of
the evaluation and its start and stop time. An `IterationState` for the log contains the
parameters, the function value, one time, the complete output of the user's function and
error messages. Neither contains everything.

**Proposal:** Everything that happens during an optimization is described by records.
Histories and logs consist of the same records. There are three types:

```python
@dataclass(frozen=True)
class StartRecord:
    step: int
    """The part of an optimization to which the record belongs, see below."""

    step_type: Literal["optimization", "multistart", "exploration"]

    problem_info: ProblemInfo
    """The class from EP-04. Contains everything that is known at the start."""

    time: float
    """The date and time at which the step started."""

    clock: float
    """Value of the clock that measures durations, at the same moment as time. With
    both, the time of an evaluation can be converted to a date."""


@dataclass(frozen=True)
class EvaluationRecord:
    step: int

    number: int
    """Position in the history. Parallel evaluations can arrive in another order."""

    batch: int
    """Entry of History.batches. States which evaluations were done at the same time."""

    params: PyTree
    fun: float | None
    task: EvalTask
    start_time: float
    stop_time: float

    overhead: float
    """Seconds that the optimizer itself needed before this evaluation."""

    constraint_time: float
    """Seconds that nonlinear constraints needed before this evaluation."""

    info: dict[str, Any] | None = None
    """Additional information that was returned by the user's function."""

    contributions: PyTree | None = None
    """Residuals or likelihood contributions. Only with store_contributions=True."""

    error: str | None = None
    """The error message if the evaluation failed."""


@dataclass(frozen=True)
class EndRecord:
    step: int

    result: OptimizeResult | None
    """The final result without the history, which is already in the records."""

    error: str | None = None


LogRecord = StartRecord | EvaluationRecord | EndRecord
```

- **Steps:** Without multistart, there is only step 0. With multistart, step 0 is the
  whole optimization, step 1 the exploration, and each local optimization has its own
  step.
- **Batches** are needed by [cost models](#ep04-parallel-costs).
- **Overhead and time for constraints** are
  [measured by optimagic](#ep04-record-overhead). If several points were submitted
  together, only the evaluation with the lowest number has these times, the others have
  zero. They are known before the evaluations start, so evaluations can still be logged
  one by one.
- **Additional information:** `info` and `error` are always stored, with or without a
  log file. Users only return `info` if they want to use it.
- **Contributions are not stored by default** because they can be large: with 10,000
  residuals and 5,000 evaluations, they need 400 megabytes.
- **Results that cannot be saved:** If a field of the final result cannot be saved, it
  is set to `None` and there is a warning.

`EvaluationRecord` and the tuples [described below](#ep05-tuples) replace the two
classes `HistoryEntry` and `IterationState`.

(ep05-loggers)=

## Loggers store the history

This section describes how histories and logs become one system.

### Current situation

A history and a log are [two separate systems](#ep05-motivation) with the same
evaluations. History plots have separate code for each. A new option, for example
whether residuals are stored, would be needed in both.

### Goals

1. **One concept instead of two.** Users who understand the history also understand
   logs.
1. **Options are set in one place.**
1. **A history can be larger than the memory.**

### Proposal

There is always a logger. It stores all records of an optimization, and where it stores
them is its own business. A `History` has no data of its own. It gets the records of one
step from the logger when they are needed.

```python
class LogReader(ABC):
    @abstractmethod
    def read_records(self) -> list[LogRecord]: ...

    def read_optimize_result(self) -> OptimizeResult: ...


class Logger(LogReader):
    @abstractmethod
    def write(self, records: Sequence[LogRecord]) -> None: ...


@dataclass
class MemoryLogger(Logger):
    """Keeps all records in memory."""

    store_params: bool = True
    """Whether the parameters of each evaluation are stored."""

    store_contributions: bool = False
    """Whether residuals or likelihood contributions are stored."""


class FileLogger(Logger):
    """Writes all records to a file."""


class NoLogger(Logger):
    """Stores nothing."""


class History:
    def __init__(self, logger: LogReader, step: int = 0): ...

    @property
    def fun(self) -> list[float | None]: ...
```

- **`logging=None` means `MemoryLogger()`.** This is what we call history collection
  now.
- **`logging="my_log.db"` means `FileLogger("my_log.db")`**, see [below](#ep05-files).
  It also keeps the records in memory by default. With `keep_in_memory=False`, they are
  only in the file and are read when someone accesses the history. For the user, both
  look the same. This is how a history that is larger than the memory can be used.
- **`History` keeps all its attributes and methods**, such as `fun`, `fun_data` and
  `params_data`. It is a view on the records of one step.
- **All options have one place: the logger.** An example is
  `logging=om.MemoryLogger(store_contributions=True)`. `run_benchmark` uses
  `MemoryLogger(store_params=False)`, see [EP-04](#ep04-no-params).
- **`collect_history` is deprecated.** It has no effect today. For the rare case that
  nothing should be stored, there is `om.NoLogger()`. The result then has no history.
- **Results can be saved and sent to other processes.** The records that are in memory
  are saved with the result, for example by `to_pickle`.

(ep05-tuples)=

### Evaluations are tuples inside optimagic

**Current situation:** For each evaluation, optimagic creates a `HistoryEntry` and an
`IterationState`. Both are frozen dataclasses. Then it copies the fields of the first
one to six lists of the history. This takes 1.1 microseconds.

**Proposal:** The code that evaluates functions stores each evaluation as one plain
tuple with the fields of an `EvaluationRecord` and appends it to a list. Nothing else is
done per evaluation: the history and the logger are not called, and there is no lock.

| **An evaluation is stored as**                          | **Microseconds** |
| ------------------------------------------------------- | ---------------- |
| dictionary with three entries (estimagic 0.4.0)         | 0.11             |
| two frozen dataclasses and six lists (`main`)           | 1.14             |
| `EvaluationRecord`, passed to a logger that uses a lock | 1.1 to 1.4       |
| `NamedTuple`                                            | 0.41             |
| plain tuple (proposal)                                  | 0.16             |

- **The difference to estimagic 0.4.0** comes from two more readings of the clock, for
  the stop time and the overhead. Each one takes 0.03 microseconds.
- **Tuples cannot be changed** after they were created, like frozen dataclasses.
- **`MemoryLogger` is not called for each evaluation.** It gets all tuples of a step
  when the step ends or fails. Until then, they are in the list to which they were
  appended.
- **`EvaluationRecord` objects are created from the tuples** when someone needs them:
  for custom loggers and in `read_records`.
- **Lists such as `history.fun` are created from the tuples** when they are used for the
  first time. This takes about one millisecond for 100,000 evaluations.
- **Threads:** Appending a tuple to a list is safe if several threads do it at the same
  time. A lock is only needed while a block is written to a file.

**Costs**

- Code that creates tuples is easier to get wrong than code with dataclasses, because
  the meaning of a value only follows from its position. The order of the fields is
  defined in one place, and tests compare complete histories.
- An evaluation needs about 220 instead of 130 bytes of memory, not counting the
  parameters.

### Costs and limits

- **Custom loggers also have to return their records**, not only write them. The
  simplest way is to contain a `MemoryLogger`, as in the
  [example below](#ep05-base-class).
- **An error in a custom logger can also damage the history.**
- **A result can depend on a file.** With `keep_in_memory=False`, the records are only
  in the log. If the file was moved or deleted, accessing the history raises an error
  with the path of the file. This only happens if users ask for it.
- **`History` is rewritten** and is needed for every optimization, with or without a log
  file. This is limited because EP-04 changes the same class anyway, and because it has
  to store tuples instead of lists in any case.
- **A `History` is no longer created from lists.** The old arguments still work
  [until version `0.7.0`](#ep05-compatibility).

We also worked out a design that avoids the first three points, in which
[histories and logs are stored separately](#ep05-separate-storage). It keeps two
concepts, two arguments and two places for options.

(ep05-files)=

## Log files

### Interface

**Current situation:** `logging` can be a path or
`SQLiteLogOptions(path, fast_logging, if_database_exists)`. Each evaluation is written
to the database immediately.

**Proposal:** `logging` can be `None`, a path, or a `Logger`. A path is the same as
`om.FileLogger(path)`:

```python
om.minimize(..., logging="my_log.db")

om.minimize(..., logging=om.FileLogger("my_log.db", if_exists="replace"))
```

`FileLogger` has the following options:

```python
@dataclass
class FileLogger(Logger):
    path: str | Path
    """The extension of the file does not matter."""

    if_exists: Literal["raise", "replace"] = "raise"

    write_every: int = 100
    """Write when there are this many unwritten evaluations."""

    write_after_seconds: float = 10
    """Write when the last time something was written is longer ago than this."""

    keep_in_memory: bool = True
    """Whether records are kept in memory after they were written."""

    store_contributions: bool = False
    """Whether residuals or likelihood contributions are stored."""
```

The option `if_exists="extend"` is removed. A log contains one optimization, which can
be a multistart optimization.

(ep05-rules)=

### When records are written

New evaluations are kept in memory. All of them are passed to the logger and written
when a new evaluation arrives and at least one of the following is true:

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

**optimagic checks the two rules, not the logger.** `write_every` and
`write_after_seconds` are attributes of [every logger](#ep05-base-class). Calling a
logger after each evaluation would take 0.16 microseconds, as much as collecting the
evaluation. Checking the rules takes 0.04.

### File format

Each time, all new records are written as one block with `cloudpickle` and appended to
the file. The first block contains the version of the file format, of optimagic and of
Python.

**Evaluations are stored as columns.** A block does not contain one object per
evaluation. It contains one sequence per field: all function values, all start times,
and so on.

- Parameters that are one-dimensional arrays become one two-dimensional array.
- A field with the same value in all evaluations of a block, such as `info=None`, is
  stored once.
- Compared to a block of `EvaluationRecord` objects, writing is six times faster (0.6
  instead of 3.8 microseconds per evaluation), and the file is more than 40 percent
  smaller.
- For other parameters, for example dictionaries, writing takes about 2 microseconds.
  Most of this is needed for the parameters themselves.

The following table shows the time per evaluation for 1,000 evaluations with 10
parameters on a laptop:

| **Format**                                           | **Write every evaluation** | **Write every 100 evaluations** |
| ---------------------------------------------------- | -------------------------- | ------------------------------- |
| SQLite with `sqlalchemy` (now)                       | 94 microseconds            | not possible                    |
| SQLite with `sqlite3` from Python's standard library | 33 microseconds            | 4 microseconds                  |
| File with blocks of columns (proposal)               | 16 microseconds            | 0.6 microseconds                |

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
- **Size:** In a prototype, 100,000 evaluations with 10 parameters needed 11 megabytes
  and could be read in 0.1 seconds.

(ep05-parallel)=

### Parallel optimizations

**Current situation:** Every process that evaluates the function writes to the database
itself.

**Proposal:** Only one process writes to a file. This makes locks unnecessary and also
works on network drives. There are three situations:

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

**Threads:** Several threads of the same process can add evaluations at the same time,
[without a lock](#ep05-tuples). `FileLogger` only uses a lock while it writes a block.

### Costs and limits

- **Up to ten seconds of evaluations can be lost if Python crashes.** Now, every
  evaluation is written immediately. `write_every=1` does the same and takes 16
  microseconds per evaluation.
- **Logs cannot be opened with database tools anymore.** They are read with
  `FileLogReader`.
- **Logs are pickle files.** Users should only open logs they trust. This is also the
  case for the current logs. Like all pickle files, logs are not made for long-term
  storage: they should be read with similar versions of Python and optimagic. For
  benchmark results, EP-04 has a [stable format](#ep04-results).
- **Logs of earlier versions cannot be read.** The error message explains that they can
  only be read with a version before `0.6.0`.

(ep05-base-class)=

## Custom loggers

**Current situation:** A new logger needs a class for its options, a class for writing
with three key-value stores, a class for reading, and entries in two registries.

**Proposal:** A logger is a subclass of `Logger` that implements `write` and
`read_records`:

```python
class Logger(LogReader):
    write_every: int = 1
    """Number of unwritten evaluations after which write is called."""

    write_after_seconds: float = 10
    """Seconds since the last call after which write is called."""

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

- **optimagic calls `write` with all new records** when one of the
  [two rules](#ep05-rules) applies. A logger does not have to count evaluations or
  measure time.
- **`get_step_logger` returns `None` by default.** Then the records of a local
  optimization are kept in the worker, returned with its result, and written by the main
  process. `FileLogger` implements all methods, because records of long local
  optimizations have to be saved earlier.
- **A step logger is sent to the worker and comes back with the result.** It can
  therefore contain records, and it must be possible to pickle it.
- **There are no registries.** `minimize` uses the logger it gets.

Here is a custom logger that shows the progress. It contains a `MemoryLogger` that
stores the records. With the defaults of the base class, it gets every evaluation
immediately:

```python
class PrintLogger(om.Logger):
    def __init__(self):
        self._memory = om.MemoryLogger()

    def write(self, records):
        self._memory.write(records)
        for rec in records:
            if isinstance(rec, om.EvaluationRecord):
                print(f"{rec.step=}, {rec.number=}, {rec.fun=}")

    def read_records(self):
        return self._memory.read_records()
```

(ep05-generality)=

```{note}
**How general is the interface?** To find out, we wrote loggers for two very different
systems against it: SQLite, a database in one file, and [MLflow](https://mlflow.org/), a
service for tracking experiments. Both work. Neither is part of this proposal.

|                                 | **SQLite logger**                   | **MLflow logger**                       |
| ------------------------------- | ----------------------------------- | --------------------------------------- |
| **Lines of code**               | 39                                  | 87                                      |
| **`write`**                     | one transaction per call            | one request with up to 1,000 numbers    |
| **`read_records`**              | one query                           | from a `MemoryLogger` inside the logger |
| **Step loggers for multistart** | a logger for the same file          | a logger for a run below the main run   |
| **`close`**                     | closes the connection               | uploads all records as one file         |
| **Time per evaluation**         | 31 microseconds, 9 in blocks of 100 | 15 milliseconds, 1.4 in blocks of 100   |

- **SQLite fits directly.** Several processes can write to one file, so nothing has to
  be merged after a local optimization. In a test, eight local optimizations in four
  processes wrote 18,000 records, and all of them could be read.
- **MLflow fits with one restriction.** It stores numbers, not records. Function values
  and parameters are sent as numbers and can be watched in its plots. Parameters of any
  type, `info` and error messages cannot be sent this way. The logger therefore keeps
  the records in memory, like the example above, and uploads them as one file at the
  end. Each step of a multistart optimization becomes its own run.
- **The rules for writing make slow systems usable.** In blocks of 100, the MLflow
  logger sends 2 requests per 100 evaluations instead of 100. It is still only useful
  for functions that take much longer than a millisecond.

The times are from a prototype on one laptop, with a local MLflow server and 12 numbers
per evaluation.
```

## Reading logs

### Interface

**Current situation:** `SQLiteLogReader` has one method for each thing that can be read:
`read_history`, `read_multistart_history`, `read_start_params` and `read_iteration`.
None of them returns an `OptimizeResult`.

**Proposal:** Every `LogReader` has the method `read_optimize_result`. It is implemented
in the base class and works for all logs:

```python
res = om.FileLogReader("my_log.db").read_optimize_result()
```

The `OptimizeResult` contains everything that could be read from a log before: the start
parameters, the history, and the local optimizations and exploration of a multistart
optimization. Therefore, no other methods are needed. History plots still accept the
path to a log. They read the result and then use the same code as for all other results.

`res.logger` still exists. It contains the logger of the optimization, which is also a
reader.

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
that is used by multistart and by the reader. `run_explorations` returns:

```python
@dataclass(frozen=True)
class ExplorationResult:
    params: list[PyTree]
    """The points with a valid function value, sorted from best to worst."""

    fun: list[float]
    """The function values in the same order."""

    history: History
    """All evaluations in the order in which they were done."""
```

The direction is part of the log and is no longer an argument for reading it.

(ep05-errors)=

## Results after errors and interruptions

**Current situation:** If an optimization fails or is stopped with `Ctrl+C`, `minimize`
raises an error. All evaluations that are not in a log file are lost.

**Proposal:** `minimize` and `maximize` still raise the error. In addition, the
exception has the attribute `optimize_result`, with or without a log file:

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
  nothing is stored because of `om.NoLogger()`.
- If local optimizations run in parallel, the ones that are still running are missing in
  the result, because their evaluations are in the workers. They are available if there
  is a log file.

## Alternatives we considered

(ep05-separate-storage)=

### Histories and logs are stored separately

We worked out this design in the same detail as the proposal. `History` keeps its own
data, the list of tuples. A logger only exists if a log file is written. It gets the new
tuples when one of its [rules](#ep05-rules) applies. With `collect_history=False`,
`res.history` is `None` and tuples are only kept until they were written. Records, file
format, reading and results of unfinished optimizations are the same as in the proposal.

|                                               | **Loggers store the history (proposal)**                                | **Separate storage**                                           |
| --------------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------- |
| **Concepts for users**                        | logging, in memory by default                                           | history and logging                                            |
| **Arguments of `minimize`**                   | `logging`                                                               | `collect_history` and `logging`                                |
| **Options such as `store_contributions`**     | only in the logger                                                      | needed for history and logger                                  |
| **Histories that are larger than the memory** | `res.history` works, but loads the records when it is used              | `res.history` is `None`; users have to read the log themselves |
| **Custom loggers**                            | must also be able to return the records, e.g. with a `MemoryLogger`     | only have to write                                             |
| **Dependence on files**                       | a result depends on the file with `keep_in_memory=False`                | a result never depends on a file                               |
| **Errors in a custom logger**                 | can also damage the history                                             | the history is not affected                                    |
| **Changes in existing code**                  | larger; `History` is rewritten and is always needed, even without a log | smaller; `History` stores tuples instead of lists              |
| **Code in the end**                           | one place that stores records                                           | two places                                                     |

**Why we don't propose it:** It has more concepts, needs options in two places and does
not solve the case of very large histories. What it avoids matters less. A result only
depends on a file if users ask for it, and `History` changes in both designs.

Separate storage would be the better choice if we expected many custom loggers that send
data somewhere else, or if we wanted to change as little as possible before version
`0.6.0`.

### Other file formats and ways to write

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

- when a log file is useful and when the history in memory is enough,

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

(ep05-compatibility)=

## Breaking changes and deprecations

The [rules for compatibility](#ep04-compatibility) of EP-04 apply.

**Deprecations**

The following still work in version `0.6.0`, but show a `FutureWarning`. They are
removed in version `0.7.0`.

| **Before**                                     | **After**                                          | **Until version `0.7.0`**          |
| ---------------------------------------------- | -------------------------------------------------- | ---------------------------------- |
| `collect_history` in `minimize` and `maximize` | `logging`; `om.NoLogger()` stores nothing          | accepted and ignored, as it is now |
| `disable_history` in `mark.minimizer`          | removed, because all algorithms collect a history  | accepted and ignored               |
| `History(direction, params, fun, ...)`         | histories are created from the records of a logger | the lists are converted to records |

**Breaking changes**

The old logger is removed before version `0.6.0`. Removed names raise an error that
shows the new code. There is no deprecation period for them, because we would have to
keep the old logger and the dependency on `sqlalchemy` until version `0.7.0`.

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
| log files of earlier versions                          | can only be read with a version before `0.6.0`       |

## Open questions

1. **Are 100 evaluations and 10 seconds good defaults?** Both numbers are proposals.
   With 10 seconds, someone who watches a running optimization sees slightly old data.
1. **Should `run_benchmark` be able to write logs?** A long benchmark run could then be
   watched and would not be lost after a crash. It needs one file per run and a way to
   collect them.
1. **Do we need additional files if multistart runs on one core?** The proposal always
   uses them, so that there is only one case in the code.

(ep05-plan)=

## Implementation

The work is divided into twelve pull requests. Each of them can be reviewed and merged
on its own. Four are shared with [EP-04](#eepbenchmarking) and only done once. They are
described in a [separate plan](ep-05-plan/plan.md), with one document per pull request.

This proposal explains what we change and why. The plan is written for agents. It
contains more examples, background information and tests.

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
