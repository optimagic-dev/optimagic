# 6. Records, `FileLogger` and `FileLogReader`

**Needs:** [3](../ep-04-plan/pr-07-complete-histories.md),
[4](../ep-04-plan/pr-08-create-optimize-result.md).

## Changes

Add the three types of records, the two base classes, `FileLogger` with the rules for
writing and additional files, and `FileLogReader` with `read_optimize_result`. They are
not used by `minimize` yet.

## Files

New modules `logging/records.py`, `logging/file_logger.py` and `logging/log_reader.py`.

## Be careful

- **`batch` is the entry of `History.batches`.** Do not calculate it from what was
  submitted together: with a batch size of four, ten points are three batches. The
  background is in [number 7 of EP-04](../ep-04-plan/pr-07-complete-histories.md).
- **The log has to contain everything a `History` needs.** `solver_type` and the number
  of free parameters are part of `ProblemInfo` in the `StartRecord`.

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
- several threads that write at the same time.

## Tests

In addition to the criteria above, a log contains ten evaluations that were submitted
together with a batch size of four. After reading, `History.batches` is the same as
before, also if the evaluations were written in a different order.
