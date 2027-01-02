# 12. How-to guide

**Needs:** [10](pr-10-switch-to-new-logger.md), [11](pr-11-results-after-errors.md).

## Changes

Rewrite the guide as described in the section on [documentation](#ep05-documentation).

## Background

The section on custom loggers can use a logger for SQLite as its example. The following
sketch is from a prototype that was written against the [interface](#ep05-base-class)
before it existed in optimagic. Names and details can change.

```python
class SQLiteLogger(om.Logger):
    write_every = 100

    def __init__(self, path):
        self.path = str(path)
        self._con = None
        self._connection().execute(
            "CREATE TABLE IF NOT EXISTS records "
            "(step INTEGER, number INTEGER, fun REAL, record BLOB)"
        )

    def _connection(self):
        if self._con is None:
            self._con = sqlite3.connect(self.path, timeout=30)
            # Settings that make writing faster. They are meant for a local disk.
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("PRAGMA synchronous=NORMAL")
        return self._con

    def __getstate__(self):
        # A connection cannot be sent to another process. The worker opens its own.
        return {"path": self.path, "_con": None}

    def write(self, records):
        rows = []
        for rec in records:
            is_evaluation = isinstance(rec, om.EvaluationRecord)
            number = rec.number if is_evaluation else None
            fun = rec.fun if is_evaluation else None
            rows.append((rec.step, number, fun, pickle.dumps(rec)))
        con = self._connection()
        with con:  # one transaction per call
            con.executemany("INSERT INTO records VALUES (?, ?, ?, ?)", rows)

    def read_records(self):
        rows = self._connection().execute("SELECT record FROM records ORDER BY rowid")
        return [pickle.loads(row[0]) for row in rows]

    def close(self):
        if self._con is not None:
            self._con.close()
            self._con = None

    def get_step_logger(self, step):
        # SQLite lets several processes write to one file, so a worker gets a logger
        # for the same file. Nothing has to be merged afterwards.
        return SQLiteLogger(self.path)
```

In the prototype, eight local optimizations in four processes wrote 18,000 records to
one file, and `read_records` returned all of them. Writing took 31 microseconds per
evaluation with `write_every=1` and 9 with `write_every=100`.

A second prototype sent evaluations to [MLflow](https://mlflow.org/), version 3.19. The
guide does not need its code, but it can mention what the prototype showed, see the
[EP](#ep05-generality):

- **MLflow stores numbers per run**, as `Metric(key, value, timestamp, step)`. It cannot
  return records, so the logger contains a `MemoryLogger` for `read_records`.
- **A `StartRecord` becomes a run.** Runs of steps above 0 get the tag
  `mlflow.parentRunId`. An `EndRecord` ends the run.
- **`time` and `clock` of the `StartRecord`** are needed to turn the `stop_time` of an
  evaluation into the date that MLflow wants.
- **Evaluations without a function value** send no function value, because a metric has
  to be a number.
- **One request takes at most 1,000 metrics.** With ten parameters, 100 evaluations are
  two requests.
- **Step loggers** write to their own run and keep their records in memory. The main
  logger only adds these records when the step logger comes back.
- **In `close`**, all records are uploaded as one file.
- **Time per evaluation** with a tracking server on the same laptop: 15 milliseconds if
  each evaluation is sent alone, 1.4 milliseconds in blocks of 100, and 0.3 milliseconds
  in blocks of 100 if only two numbers are sent per evaluation.

## Be careful

- **Do not add a logger for SQLite or MLflow to optimagic.** The EP only uses them to
  show that the interface is general.
- **The example in the guide must not need optional packages.** `sqlite3` is part of
  Python.
- **A logger that is sent to workers has to be picklable.** The sketch therefore opens
  its connection when it is used for the first time.

## Files

`docs/source/how_to/how_to_logging.ipynb`,
`docs/source/how_to/how_to_criterion_function.ipynb`,
`docs/source/explanation/internal_optimizers.md`.

## Done when

All points are covered and the notebook runs without errors.
