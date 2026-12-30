---
orphan: true
---

(ep04-plan-overview)=

# Plan for EP-04: Benchmarking

This plan divides [EP-04](#eepbenchmarking) into pull requests. It is written for
agents. Each pull request can be done by one agent, and can be reviewed and merged on
its own.

**The EP decides what is built, the plan explains how.** Each document contains the
changes, the criteria for being finished and, where we know more, background
information, mistakes to avoid, examples and tests.

## Rules for all pull requests

1. **Read first:** the document of the pull request, the sections of the EP it links to,
   the documents of the pull requests it needs, the
   [contributor guide](../how_to_contribute.md) and the [style guide](../styleguide.md).
1. **Stay within the described scope.** If the design does not work, or if the plan and
   the EP contradict each other, stop and discuss it in the pull request.
1. **Add tests that fail without the change.** Values in tests of plots and reports are
   calculated by hand on small examples. All tests that a document lists are part of the
   pull request.
1. **Update docstrings, the documentation and `CHANGES.md`.** Breaking changes and
   deprecations are listed separately, see the [EP](#ep04-compatibility).
1. **Run** the affected tests while working and `pixi run tests` at the end.
1. **Keep the plan up to date.** If you learn something that a later pull request needs,
   add it to the section "Be careful" of its document.

Paths in the documents are relative to `src/optimagic`, unless they start with `docs`,
`tests` or a dot.

## Working documents

- The [list of algorithms to fix](algorithms-to-fix.md) contains what we measured for
  each algorithm. Numbers 2 to 6 are based on it and remove the entries they fix.
- The [draft of the skill](skill-draft.md) is the basis for
  [number 32](pr-32-skill-for-agents.md).

## Overview

| **No.** | **Pull request**                                                                                        | **Needs**                                                                                                                                                           | **Before 0.6.0** |
| ------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| 1       | [Fix errors in benchmark plots](pr-01-errors-in-benchmark-plots.md)                                     |                                                                                                                                                                     | yes              |
| 2       | [Fix pygmo algorithms that don't respect budgets](pr-02-budgets-of-pygmo-algorithms.md)                 |                                                                                                                                                                     | yes              |
| 3       | [Fix other algorithms that don't respect budgets](pr-03-budgets-of-other-algorithms.md)                 |                                                                                                                                                                     | yes              |
| 4       | [Histories for all algorithms](pr-04-histories-for-all-algorithms.md)                                   |                                                                                                                                                                     | yes              |
| 5       | [Names of convergence options](pr-05-names-of-convergence-options.md)                                   |                                                                                                                                                                     | yes              |
| 6       | [Turn off all convergence criteria](pr-06-turn-off-convergence-criteria.md)                             | [5](pr-05-names-of-convergence-options.md)                                                                                                                          | yes              |
| 7       | [Complete histories](pr-07-complete-histories.md)                                                       |                                                                                                                                                                     | yes              |
| 8       | [One function for every `OptimizeResult`](pr-08-create-optimize-result.md)                              |                                                                                                                                                                     | yes              |
| 9       | [Cost models](pr-09-cost-models.md)                                                                     | [7](pr-07-complete-histories.md)                                                                                                                                    | yes              |
| 10      | [Cost models in history plots](pr-10-cost-models-in-history-plots.md)                                   | [9](pr-09-cost-models.md)                                                                                                                                           | yes              |
| 11      | [`BenchmarkResults`](pr-11-benchmark-results.md)                                                        | [1](pr-01-errors-in-benchmark-plots.md), [7](pr-07-complete-histories.md), [8](pr-08-create-optimize-result.md)                                                     | yes              |
| 12      | [Judging results and cost models in benchmarks](pr-12-judging-results-and-cost-models.md)               | [9](pr-09-cost-models.md), [11](pr-11-benchmark-results.md)                                                                                                         | yes              |
| 13      | [Default budget](pr-13-default-budget.md)                                                               | [2](pr-02-budgets-of-pygmo-algorithms.md), [3](pr-03-budgets-of-other-algorithms.md), [6](pr-06-turn-off-convergence-criteria.md), [11](pr-11-benchmark-results.md) | yes              |
| 14      | [Extend `profile_plot`](pr-14-extend-profile-plot.md)                                                   | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |
| 15      | [Extend `convergence_plot`](pr-15-extend-convergence-plot.md)                                           | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |
| 16      | [Save and load results](pr-16-save-and-load-results.md)                                                 | [11](pr-11-benchmark-results.md)                                                                                                                                    | no               |
| 17      | [Repetitions](pr-17-repetitions.md)                                                                     | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |
| 18      | [`solution_cost_plot`](pr-18-solution-cost-plot.md)                                                     | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |
| 19      | [`accuracy_plot`](pr-19-accuracy-plot.md)                                                               | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |
| 20      | [`benchmark_summary` and `comparison_plot`](pr-20-benchmark-summary-and-comparison-plot.md)             | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |
| 21      | [Information in `BenchmarkFunction` and `BenchmarkProblem`](pr-21-information-in-benchmark-function.md) |                                                                                                                                                                     | no               |
| 22      | [Arguments that add difficulties (two pull requests)](pr-22-arguments-that-add-difficulties.md)         | [21](pr-21-information-in-benchmark-function.md)                                                                                                                    | no               |
| 23      | [General benchmark sets (five pull requests)](pr-23-general-benchmark-sets.md)                          | [21](pr-21-information-in-benchmark-function.md), [27](pr-27-training-validation-test.md)                                                                           | no               |
| 24      | [Special benchmark sets (five pull requests)](pr-24-special-benchmark-sets.md)                          | [21](pr-21-information-in-benchmark-function.md), [27](pr-27-training-validation-test.md)                                                                           | no               |
| 25      | [Documentation on comparing optimizers](pr-25-documentation-on-comparing-optimizers.md)                 | [14](pr-14-extend-profile-plot.md) to [20](pr-20-benchmark-summary-and-comparison-plot.md)                                                                          | no               |
| 26      | [Workers don't receive the history](pr-26-workers-without-history.md)                                   |                                                                                                                                                                     | no               |
| 27      | [Training, validation and test functions](pr-27-training-validation-test.md)                            | [11](pr-11-benchmark-results.md), [21](pr-21-information-in-benchmark-function.md)                                                                                  | no               |
| 28      | [`improvement_report`](pr-28-improvement-report.md)                                                     | [12](pr-12-judging-results-and-cost-models.md), [27](pr-27-training-validation-test.md), [33](pr-33-scalar-metrics.md)                                              | no               |
| 29      | [Guide and scripts for developing algorithms](pr-29-guide-on-developing-algorithms.md)                  | [22](pr-22-arguments-that-add-difficulties.md), [27](pr-27-training-validation-test.md), [28](pr-28-improvement-report.md)                                          | no               |
| 30      | [First functions in Rust](pr-30-first-functions-in-rust.md)                                             | [11](pr-11-benchmark-results.md), [21](pr-21-information-in-benchmark-function.md)                                                                                  | no               |
| 31      | [All other functions in Rust (several pull requests)](pr-31-all-other-functions-in-rust.md)             | [30](pr-30-first-functions-in-rust.md)                                                                                                                              | no               |
| 32      | [Skill for agents](pr-32-skill-for-agents.md)                                                           | [25](pr-25-documentation-on-comparing-optimizers.md), [29](pr-29-guide-on-developing-algorithms.md)                                                                 | no               |
| 33      | [Scalar metrics](pr-33-scalar-metrics.md)                                                               | [12](pr-12-judging-results-and-cost-models.md)                                                                                                                      | no               |

Numbers 1 to 5, 7, 8, 21 and 26 can start immediately and in parallel. Numbers 14 to 20
are independent of each other, but several of them change `visualization/backends.py`.
Numbers 4, 7, 8 and 26 are also needed for [EP-05](../ep-05-plan/plan.md) and are only
done once.

## Parallel optimizers

Costs of parallel optimizers can be wrong although all plots look plausible. They are
calculated from `History.batches`, which passes through several pull requests:

1. [Number 7](pr-07-complete-histories.md) explains what `History.batches` means and why
   it does not change.
1. [Number 9](pr-09-cost-models.md) calculates the costs from it.
1. [Number 10](pr-10-cost-models-in-history-plots.md) and
   [number 12](pr-12-judging-results-and-cost-models.md) use the costs in plots.
1. [Number 16](pr-16-save-and-load-results.md) and
   [number 6 of EP-05](../ep-05-plan/pr-06-records-and-file-logger.md) save it.

Test changes to any of these with `pounders` on one core, which submits several points
at once, and with `tranquilo_ls` with a batch size larger than one. Optimizers that
evaluate one point at a time do not reveal these errors.

tranquilo 0.1.1 crashes in the parallel line search with NumPy 2.5, because
`np.row_stack` was removed. Tests that use `acceptance_decider="classic_line_search"`
need a version in which this is fixed or an older NumPy.

```{toctree}
---
hidden:
maxdepth: 1
---
algorithms-to-fix.md
skill-draft.md
pr-01-errors-in-benchmark-plots.md
pr-02-budgets-of-pygmo-algorithms.md
pr-03-budgets-of-other-algorithms.md
pr-04-histories-for-all-algorithms.md
pr-05-names-of-convergence-options.md
pr-06-turn-off-convergence-criteria.md
pr-07-complete-histories.md
pr-08-create-optimize-result.md
pr-09-cost-models.md
pr-10-cost-models-in-history-plots.md
pr-11-benchmark-results.md
pr-12-judging-results-and-cost-models.md
pr-13-default-budget.md
pr-14-extend-profile-plot.md
pr-15-extend-convergence-plot.md
pr-16-save-and-load-results.md
pr-17-repetitions.md
pr-18-solution-cost-plot.md
pr-19-accuracy-plot.md
pr-20-benchmark-summary-and-comparison-plot.md
pr-21-information-in-benchmark-function.md
pr-22-arguments-that-add-difficulties.md
pr-23-general-benchmark-sets.md
pr-24-special-benchmark-sets.md
pr-25-documentation-on-comparing-optimizers.md
pr-26-workers-without-history.md
pr-27-training-validation-test.md
pr-28-improvement-report.md
pr-29-guide-on-developing-algorithms.md
pr-30-first-functions-in-rust.md
pr-31-all-other-functions-in-rust.md
pr-32-skill-for-agents.md
pr-33-scalar-metrics.md
```
