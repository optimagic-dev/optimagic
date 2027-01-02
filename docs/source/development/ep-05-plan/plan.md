---
orphan: true
---

(ep05-plan-overview)=

# Plan for EP-05: Unified histories and logging

This plan divides [EP-05](#eeplogging) into pull requests. It is written for agents. The
[rules for all pull requests](../ep-04-plan/plan.md) of EP-04 also apply here.

## Overview

| **No.** | **Pull request**                                                                         | **Needs**                                                                                                                         | **Before 0.6.0** |
| ------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| 1       | [Workers don't receive the history](../ep-04-plan/pr-26-workers-without-history.md)      |                                                                                                                                   | no               |
| 2       | [Histories for all algorithms](../ep-04-plan/pr-04-histories-for-all-algorithms.md)      |                                                                                                                                   | yes              |
| 3       | [Complete histories](../ep-04-plan/pr-07-complete-histories.md)                          |                                                                                                                                   | yes              |
| 4       | [One function for every `OptimizeResult`](../ep-04-plan/pr-08-create-optimize-result.md) |                                                                                                                                   | yes              |
| 5       | [Results of parallel evaluations one by one](pr-05-results-one-by-one.md)                | [1](../ep-04-plan/pr-26-workers-without-history.md)                                                                               | yes              |
| 6       | [Records, `FileLogger` and `FileLogReader`](pr-06-records-and-file-logger.md)            | [3](../ep-04-plan/pr-07-complete-histories.md), [4](../ep-04-plan/pr-08-create-optimize-result.md)                                | yes              |
| 7       | [Loggers store the history](pr-07-connect-loggers-and-histories.md)                      | [2](../ep-04-plan/pr-04-histories-for-all-algorithms.md), [5](pr-05-results-one-by-one.md), [6](pr-06-records-and-file-logger.md) | yes              |
| 8       | [Multistart](pr-08-multistart.md)                                                        | [7](pr-07-connect-loggers-and-histories.md)                                                                                       | yes              |
| 9       | [Plots with logs](pr-09-plots-with-logs.md)                                              | [8](pr-08-multistart.md)                                                                                                          | yes              |
| 10      | [Switch to the new logger, remove the old code](pr-10-switch-to-new-logger.md)           | [9](pr-09-plots-with-logs.md)                                                                                                     | yes              |
| 11      | [Results after errors and interruptions](pr-11-results-after-errors.md)                  | [8](pr-08-multistart.md)                                                                                                          | no               |
| 12      | [How-to guide](pr-12-how-to-guide.md)                                                    | [10](pr-10-switch-to-new-logger.md), [11](pr-11-results-after-errors.md)                                                          | no               |

Numbers 1 to 4 can start immediately. Number 2 builds on
[#684](https://github.com/optimagic-dev/optimagic/pull/684), which added the argument
`batch_evaluator` to `minimize` and is merged. Numbers 1 to 4 are part of the
[plan for EP-04](../ep-04-plan/plan.md) and are only done once. Until number 10 is
merged, a path as `logging` still creates a SQLite database, and the new logger is only
used if someone passes a `FileLogger`. This way, the main branch always works.

**Time per evaluation is a goal of the EP.** Collecting a history should cost about as
much as in estimagic 0.4.0, and a log should add about one microsecond.
[Number 6](pr-06-records-and-file-logger.md) and
[number 7](pr-07-connect-loggers-and-histories.md) contain the numbers from a prototype,
what is allowed per evaluation, and what has to be measured in the pull request.

**EP-04 waits for two of these pull requests.** Its
[benchmark results](../ep-04-plan/pr-11-benchmark-results.md) need number 7, and
[multistart in benchmarks](../ep-04-plan/pr-36-multistart-in-benchmarks.md) needs number
8\. The maintainer decided this on 2027-01-01, so that EP-04 does not need code that is
replaced later.

**Loggers store the history.** The maintainer decided this on 2027-01-02, see the
[EP](#ep05-loggers). The design in which histories and logs are stored separately is
only described as an [alternative](#ep05-separate-storage). Do not implement parts of
it, such as `HistoryOptions` or a `collect_history=False` that works.

```{toctree}
---
hidden:
maxdepth: 1
---
pr-05-results-one-by-one.md
pr-06-records-and-file-logger.md
pr-07-connect-loggers-and-histories.md
pr-08-multistart.md
pr-09-plots-with-logs.md
pr-10-switch-to-new-logger.md
pr-11-results-after-errors.md
pr-12-how-to-guide.md
```
