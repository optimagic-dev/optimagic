# 17. Repetitions

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

## Changes

See the section on [repetitions](#ep04-repetitions). Add `n_repetitions` and `seed` to
`run_benchmark`. Every run gets a seed for its optimizer and for its noise. Both are
stored in `BenchmarkResult`. Profiles and reports weight repetitions.

## Files

`benchmarking/`, `visualization/profile_plot.py`.

## Which runs are repeated

- **Repeated:** the problem has noise, or the algorithm has an option `seed` that the
  user did not set in the options of the optimizer.
- **Not repeated:** everything else. Such a run has the repetition number 0.
- **Noise with a random optimizer** gives `n_repetitions` runs. Repetition `r` uses the
  noise seed and the optimizer seed of `r`. Do not combine every noise seed with every
  optimizer seed.
- **A user who sets the seed of an algorithm** still gets repetitions on a noisy
  problem. They differ in the noise only.

## Seeds

- **`seed` of `run_benchmark`** accepts a number, a `numpy.random.Generator` or `None`,
  see the [EP](#ep04-seeds). It is converted to one number, which is stored in
  `BenchmarkRunInfo.seed`.
- **The seed of the optimizer** is derived from this number, the names of the problem
  and the optimizer and the number of the repetition, as described under "Seeds" in
  [number 34](pr-34-classes-for-benchmark-problems.md). It is always set, also with
  `n_repetitions=1`. Otherwise, a random algorithm draws other numbers in every run.
- **The seed of the noise** is derived from `BenchmarkProblem.seed` and the number of
  the repetition. It does not depend on the optimizer or on `seed` of `run_benchmark`.
  For repetition 0, it is `BenchmarkProblem.seed` itself, so that the first repetition
  is the run without repetitions.
- **Every run gets its own copy of the problem**, made with
  `dataclasses.replace(problem, seed=noise_seed)`, and takes `fun` from it once. A
  function that was taken from a problem belongs to one run. Never use it in a second
  one: its generator has already drawn numbers.
- **Workers get numbers, never a generator.**
- **Store both seeds** in `BenchmarkResult.optimizer_seed` and
  `BenchmarkResult.noise_seed`. They are `None` if the optimizer has no option `seed` or
  the user set it, and if the problem has no noise.

## How repeated runs are judged

The EP states the rules. In detail:

- **Weights:** Each of the `k` repetitions that are used for a problem adds `1 / k`
  problems.
- **The lowest cost of a problem**, by which a performance profile divides, is
  calculated for each repetition: the lowest cost of all optimizers in repetition `r`. A
  run that was not repeated is used in every repetition. OptiProfiler does the same
  (`denominator_perf` in its `plotting.py`).
- **Different numbers of repetitions:** For each problem, everything that compares with
  the lowest cost uses the first `m` repetitions, where `m` is the smallest number of
  repetitions among the optimizers that were repeated on this problem. The others are
  ignored. Show one `UserWarning` per call that names the optimizers and the numbers.
  This applies to performance profiles, `profile_score` and the column of
  `benchmark_summary` that counts how often an optimizer had the lowest cost.
- **Everything else uses all repetitions:** profiles without normalization,
  `cost_score`, `convergence_score`, `improvement_report`, `solution_cost_plot` and
  `convergence_criteria_report`.
- **Scores and `improvement_report`:** Average over the repetitions of an optimizer on a
  problem first, then over problems. For `cost_score` and `improvement_report`, this is
  the average of the logarithm of the cost, in which an unsolved repetition counts with
  the penalty. Both use the same rule, so the ratio of two scores stays the saving that
  the report shows.
- **`solution_cost_plot`** draws the median of the solved repetitions in a cell. This is
  only a way of drawing.

[Number 18](pr-18-solution-cost-plot.md), [28](pr-28-improvement-report.md),
[32](pr-32-scalar-metrics.md) and [37](pr-37-convergence-criteria-report.md) refer to
these rules. If one of them is merged first, it implements its part.

## Background

- **Today's results with noise depend on the other runs.** `get_benchmark_problems`
  creates one generator with `get_rng(seed)` and passes it to the functions of all
  problems. With the same `seed`, the histories of `scipy_neldermead` on three noisy
  Moré-Wild problems were identical in two identical calls, but differed with
  `n_cores=2` instead of 1, with one problem left out and with one optimizer added. The
  script is `noise_cores.py` in the notes of the EP.
- **Today's random algorithms get no seed.** 40 of the 45 options `seed` in
  `optimizers/` have the default `None`.
- **An earlier version of this plan** divided by the lowest median cost over the
  repetitions of an optimizer. The maintainer replaced it on 2027-01-01 by the rule of
  OptiProfiler, because ratios could fall below one and the median is not defined if an
  optimizer solves a problem in fewer than half of its repetitions.
- **The default of one repetition** was confirmed by the maintainer on 2027-01-01.
  OptiProfiler uses five runs if its noise is random or a solver is marked as random.

## Be careful

- **An option `seed` does not guarantee reproducible results.** The documentation of the
  pyswarms algorithms says that the seed only applies to the start positions. In our
  test, `pygad` also evaluated different points with the same seed. Fix this in the
  algorithms or list them with a reason in the documentation.
- **Libraries that use NumPy's global random state** give results that depend on the
  runs before them in the same process. The test below finds them.
- **Algorithms that adapt to the batch size** give different results for different
  numbers of cores in their own options. "Several cores" in the criteria below are the
  cores of `run_benchmark` and not those of the optimizer.
- **Evaluations inside a run stay in one process.** `run_benchmark` uses
  `batch_evaluator="sequential"` from [number 39](pr-39-sequential-batch-evaluator.md),
  so the noise is drawn in the order in which the optimizer submitted its points. Do not
  evaluate noisy functions in workers: every worker would get a copy of the generator in
  the same state.

## Done when

- The same seed leads to the same results for every algorithm with an option `seed` and
  for noisy problems: in a second call, with several cores in `run_benchmark`, with an
  additional optimizer and with a problem left out. Algorithms that fail this test are
  fixed or listed.
- With `n_repetitions=3`, repetition 0 is identical to the run with `n_repetitions=1`.
- A deterministic algorithm runs once on a problem without noise and three times on a
  noisy one. A random algorithm on a noisy problem runs three times, not nine.
- The weights and the lowest cost per repetition are tested on a small example written
  by hand. A second example has two optimizers with three and five repetitions: the
  profile uses three and shows the warning.
