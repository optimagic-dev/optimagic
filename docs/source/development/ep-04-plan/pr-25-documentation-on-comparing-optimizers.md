# 25. Documentation on comparing optimizers

**Needs:** [14](pr-14-extend-profile-plot.md) to
[20](pr-20-benchmark-summary-and-comparison-plot.md). Benchmark sets,
`convergence_criteria_report` ([number 37](pr-37-convergence-criteria-report.md)) and
`improvement_report` ([number 28](pr-28-improvement-report.md)) are added to the guide
when they are finished.

## Changes

Rewrite the how-to guide, and add the background page and the list of benchmark sets.
The [EP](#ep04-documentation) explains why. The content is described below.

- **The guide** follows one complete example, from the question to a short written
  conclusion. Best practices are explained at the step where they matter and repeated as
  a checklist at the end. The address of the page does not change.
- **The background page** explains performance profiles, cost models, tolerances and
  overfitting, with the literature and the experiments from the EP. The guides link to
  it and stay short.
- **The list of benchmark sets** is created from the code when the documentation is
  built. For each set, it shows the purpose, the source and the suitable optimizers. For
  each function, it shows the family, the split, the numbers of parameters for which it
  is used and whether it is differentiable.
- **Docstrings** explain what each function and argument does.

## Files

`docs/source/how_to/how_to_benchmarking.ipynb`,
`docs/source/explanation/benchmarking.md`, `docs/source/reference/benchmark_sets.md`.

## Best practices in the guide

Most of these points follow the recommendations of
[Beiranvand, Hare and Lucet (2017)](https://arxiv.org/abs/1709.08242) and
[Bartz-Beielstein et al. (2020)](https://arxiv.org/abs/2007.03488).

### Before running anything

- **Start with a question**, for example "Which optimizer should I use for a likelihood
  function with 20 parameters and closed form derivatives?". It determines the problems,
  the cost model and the plot.
- **Choose problems that are similar to your own.** Do not mix problems of very
  different sizes or types and then look at one average. If you have a fast version of
  your own problem, add it.
- **Use enough problems.** Beiranvand, Hare and Lucet recommend at least 20. With fewer
  problems, the result is an example and not a benchmark.
- **Compare what can be compared.** Give all optimizers the same start points and the
  same information. Either tune all optimizers or none. Remember that default options
  differ, for example for the first step size.

### Running

- **Start small**, with few problems and a low limit on evaluations. Look at the
  `traceback_report` before you start a long run.
- **Leave convergence criteria turned off**, unless the question is when optimizers
  stop. For this question, the guide shows
  [`convergence_criteria_report`](pr-37-convergence-criteria-report.md) and
  `judged_point="returned"`.
- **Know the two cost models.** The one in `run_benchmark` decides when a run ends. The
  one in a plot decides how its evaluations are priced. Keep the default in
  `run_benchmark` unless you only use one cost model with higher prices. If a plot uses
  lower prices than the run, lines become dashed early. The guide shows this with one
  example, see the section on [budgets](#ep04-budgets).
- **Strict tolerances need a strict target.** Runs end when seven digits of the function
  value are correct. Set `target_precision` if you judge with a stricter tolerance.
- **If accurate parameters matter, use a stricter tolerance.** Results are only judged
  by function values. On problems with a unique solution whose function value clearly
  reacts to all parameters, two more digits in the function value give about one more
  digit in the parameters.
- **Use at least five repetitions for random algorithms and noisy problems.** The
  default is one.
- **Save the results**, and merge them with later runs instead of running everything
  again.

### Interpreting and reporting

- **Know what a cost model cannot do.** It changes prices, not the run. If runs used
  closed form derivatives, `"numerical"` assumes that numerical derivatives would have
  been as precise. The difference is usually small. It grows for strict tolerances and
  for functions with noise or jumps. `use_closed_form_jac=False` measures it. The same
  warning is part of the background page.
- **Choose the cost model that fits your application.** Check whether the conclusion
  changes with other prices. If it does, report that.
- **Consider the overhead of the optimizers.** By default, it is ignored. If your
  function takes less than about a second, repeat the plot with recorded overhead and
  the duration of your function. If you publish results about a new optimizer, always
  show both.
- **Look at more than one plot and tolerance.** The guide has a table that maps
  questions to plots:

| **Question**                                   | **Plot or report**                                                    |
| ---------------------------------------------- | --------------------------------------------------------------------- |
| Which optimizer solves most problems?          | `profile_plot` with several tolerances                                |
| How accurate is the solution after my budget?  | `accuracy_plot`                                                       |
| Which problems are difficult for an optimizer? | `solution_cost_plot`                                                  |
| What happens on one problem?                   | `convergence_plot`                                                    |
| Which of two optimizers is better, and where?  | `comparison_plot`                                                     |
| Is the new version of an algorithm better?     | `improvement_report`                                                  |
| Did something go wrong?                        | `traceback_report`, share of exhausted budgets in `benchmark_summary` |

- **Data profiles** are [not available](#ep04-data-profiles). The guide says which
  profile answers their question and how to build one from `return_data=True`.
- **Read the plots correctly.** This covers solid, dashed and horizontal lines, and that
  performance profiles only identify the best optimizer. For a comparison of two
  optimizers, `comparison_plot` is better.
- **Report what others need to repeat the benchmark:** question, problems, optimizers
  with their options, how the options were chosen, cost model, limits, repetitions,
  seeds and versions. Most of this is stored in the results.
- **Report failures and limits.** This includes problems that an otherwise good
  optimizer cannot solve.

The guide also explains for which purposes other projects are a better choice.

## Examples

These should be part of the guide:

- **Measured prices for a single problem.** A user has a closed form derivative that is
  much cheaper than automatic differentiation. They measure the durations of the
  function and the derivative once and write a cost model that returns them, see
  [number 9](pr-09-cost-models.md). `criterion_plot` then shows how long an optimization
  takes, with the same prices for all optimizers.
- **Optimizers with different numbers of cores**, see the example in
  [number 12](pr-12-judging-results-and-cost-models.md). It explains why parallel
  optimizers have to run once for each number of cores.
- **A parallel optimizer and L-BFGS-B with parallel numerical derivatives.** The number
  of cores has to be the same in the options of the parallel optimizer and in the
  [custom cost model](#ep04-custom-prices). There is no warning if they differ.

## Done when

All best practices from above are covered and the guide contains one complete example
with a written conclusion. The list of sets is created from the code, and a test checks
that each set has a description. The documentation builds without errors.
