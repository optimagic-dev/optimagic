# 6. Records, `FileLogger` and `FileLogReader`

**Needs:** [3](../ep-04-plan/pr-07-complete-histories.md),
[4](../ep-04-plan/pr-08-create-optimize-result.md).

## Changes

Add the three types of records, the two base classes, `FileLogger` with the rules for
writing and additional files, and `FileLogReader` with `read_optimize_result`. They are
not used by `minimize` yet.

- **`Logger` is a subclass of `LogReader`**, because
  [loggers store the history](#ep05-loggers). `FileLogger` implements `read_records` by
  reading its own file. The option `keep_in_memory` is added in
  [number 7](pr-07-connect-loggers-and-histories.md).
- **Rows:** The module with the records also defines the
  [tuple for one evaluation](#ep05-tuples), called row below: the order of its fields
  and functions that convert rows to `EvaluationRecord` objects and back.
- **Rules for writing:** `Logger` has the attributes `write_every` and
  `write_after_seconds`. The logger does not check them. This is done by the code that
  collects the rows, see [number 7](pr-07-connect-loggers-and-histories.md). In this
  pull request, a small helper does it for the tests.
- **Blocks of columns:** `FileLogger` writes the evaluations of a block as columns.
- **Rows for built-in loggers:** optimagic passes rows to a private method of the
  logger. In the base class, this method creates `EvaluationRecord` objects and calls
  `write`. `FileLogger` replaces it and writes the rows directly.

## Files

New modules `logging/records.py`, `logging/file_logger.py` and `logging/log_reader.py`.

## Background

The following sketch is from a prototype. It passed the round trips listed under "Done
when". Names and details can change.

```python
# The order of the fields in a row. A list of rows belongs to one step, so the step is
# not part of a row.
ROW_FIELDS = (
    "params",
    "fun",
    "task",
    "start_time",
    "stop_time",
    "overhead",
    "constraint_time",
    "number",
    "batch",
    "info",
    "contributions",
    "error",
)
PARAMS, NUMBER, BATCH = 0, 7, 8


def rows_to_block(step, first_position, rows):
    """Turn rows into columns. A column with only one value is stored once."""
    out = []
    for i, column in enumerate(zip(*rows, strict=True)):
        first = column[0]
        if i == PARAMS:
            if len(rows) > 1 and type(first) is np.ndarray and first.ndim == 1:
                try:
                    stacked = np.array(column)
                except ValueError:  # arrays of different length
                    stacked = None
                if (
                    stacked is not None
                    and stacked.ndim == 2
                    and stacked.dtype == first.dtype
                ):
                    column = stacked
            out.append((False, column))
        elif first is None or type(first) is EvalTask or type(first) is float:
            is_constant = column.count(first) == len(column)
            out.append((True, first) if is_constant else (False, column))
        else:
            out.append((False, column))
    return (step, first_position, len(rows), out)


def block_to_rows(block):
    step, first_position, n, columns = block
    full = [[col] * n if constant else list(col) for constant, col in columns]
    return step, first_position, list(zip(*full, strict=True))


def order_rows(rows):
    """Fill in numbers and batches and sort by number."""
    numbered = []
    needs_sorting = False
    for position, row in enumerate(rows):
        number = row[NUMBER]
        if number is None:
            number = position
        else:
            needs_sorting = True
        numbered.append((*row[:NUMBER], number, *row[NUMBER + 1 :]))
    if needs_sorting:
        numbered.sort(key=lambda row: row[NUMBER])
    out = []
    batch = -1
    for row in numbered:
        batch = batch + 1 if row[BATCH] is None else row[BATCH]
        out.append((*row[:BATCH], batch, *row[BATCH + 1 :]))
    return out
```

**Numbers from the prototype**, per evaluation with ten parameters and
`write_every=100`:

| **Content of a block**                           | **Microseconds** | **Megabytes for 100,000** |
| ------------------------------------------------ | ---------------- | ------------------------- |
| `EvaluationRecord` objects                       | 3.8              | 20                        |
| rows                                             | 2.2              | 16                        |
| columns, parameters are arrays                   | 0.5 to 0.6       | 11                        |
| columns, parameters are dictionaries with arrays | 1.8 to 2.0       | 14                        |

Larger blocks are not faster: 10,000 instead of 100 evaluations per block saved less
than 0.2 microseconds. With `write_every=1`, writing takes about 16 microseconds per
evaluation in all variants. Most of it is needed to start pickling and to flush the
file.

## Be careful

- **`batch` is the entry of `History.batches`.** Do not calculate it from what was
  submitted together: with a batch size of four, ten points are three batches. The
  background is in [number 7 of EP-04](../ep-04-plan/pr-07-complete-histories.md).
- **The log has to contain everything a `History` needs.** `solver_type` and the number
  of free parameters are part of `ProblemInfo` in the `StartRecord`.
- **`number` and `batch` are `None` in most rows.** For evaluations that were done one
  after the other, the number is the position in the list and the batch is one more than
  the batch before. Only evaluations of a parallel batch have both, because their
  results arrive in any order. A block therefore stores the position of its first row.
- **Arrays of parameters keep their type.** Only stack them if all are one-dimensional
  arrays of the same length, and if the result has the same `dtype`. Integer arrays stay
  integers. A block with one evaluation is not stacked.
- **Check the type before comparing values.** `info` and `contributions` can contain
  arrays. Comparing them with `==` does not give `True` or `False`.
- **Use `cloudpickle`.** With `pickle`, writing was only 10 percent faster. It cannot
  save classes that are defined in a notebook in a way that another process can read.
- **Never replace the list of rows.** Other threads can append at any time. Inside the
  lock, read the length of the list, write the rows up to this length and remember the
  length.

## Done when

Tests create records by hand and cover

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
- several threads that append rows while blocks are written: every evaluation is in the
  file exactly once.

A round trip with `write_every` of 1, 4 and 100 returns equal rows with equal types for
`params` that are

- float arrays, integer arrays and arrays of different lengths,
- dictionaries with arrays, and scalars,

and for rows in which only some evaluations have `info`, an error, a time for
constraints or no function value.

A measurement in the pull request shows the time that writing adds per evaluation, for
`params` that are an array of length ten and `write_every=100`. The goal is at most one
microsecond. This number is a proposal. If it cannot be reached, say so in the pull
request and update the [EP](#eeplogging).

## Tests

In addition to the criteria above, a log contains ten evaluations that were submitted
together with a batch size of four. After reading, `History.batches` is the same as
before, also if the evaluations were written in a different order.

In the prototype, three evaluations were followed by ten parallel ones and three more.
After reading, the numbers were 0 to 15 and the batches were

```python
[0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 7, 8]
```
