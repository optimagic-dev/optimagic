# 32. Add scalar metrics

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the budget of each run.

## Changes

Add `profile_score`, `cost_score` and `convergence_score` as described in the section on
[scalar metrics](#ep04-scalar-metrics). The code in the EP is the core of each function.
It was tested on real results. The EP shows it as `_profile_score`, `_cost_score` and
`_convergence_score`, which take prepared tables. The public functions take the results
as only positional argument.

`convergence_score` takes one number as `precision`, with the default `1e-7`. The other
two take a sequence of tolerances or one number.

The defaults `max_ratio=20`, `penalty_factor=2` and the four tolerances are proposals.
The maintainer accepted them on 2027-01-02 with the remark that experiments during the
implementation may change them.

## Files

One new file in `benchmarking/`.

## Be careful

- **Costs above `max_cost` have to be infinite** before the scores are calculated.
  Otherwise, a problem that was solved after `max_cost` can count less than an unsolved
  one.
- **Common problems:** Scores are calculated on the problems for which all selected
  optimizers have results. If problems are left out, show one `UserWarning` per call
  with the number of problems that are left out and up to five of their names. Raise an
  error if no problem is left. The maintainer decided this on 2027-01-02, in analogy to
  the rule for different numbers of repetitions. Implement it once, in the function that
  prepares the data for plots and scores
  ([number 12](pr-12-judging-results-and-cost-models.md)), with an argument that turns
  it off for `convergence_plot` and `solution_cost_plot`.
- **Direction:** The first sentence of each docstring says whether a higher or a lower
  score is better. `cost_score` is the only one for which lower is better.
- **Problems that no optimizer solved** lead to `inf / inf` in `profile_score`. They
  stay in the average with zero points for everyone, as in a profile.
- **Repetitions in `profile_score`:** The lowest cost of a problem is calculated for
  each repetition, from the runs of all optimizers in this repetition. If optimizers
  have different numbers of repetitions, only the first ones are used, with a warning.
  `profile_plot` uses the same rule, because the score is the area under this plot. The
  rule is defined in [number 17](pr-17-repetitions.md).
- **Repetitions in general:** Average over the repetitions of a problem first.
  Otherwise, problems have different weights if only some optimizers are repeated. The
  rules for all plots and reports are in [number 17](pr-17-repetitions.md).
- **`max_cost` depends on the price of an evaluation.** The default is the
  [budget](pr-13-budgets.md) of each run times `cost_model.fun`. With `fun=0.01`, it is
  measured in seconds.
- **Weights:** Average over the tolerances of a problem first, then over the problems of
  a family, then over families. The code in the EP shows the calculation with equal
  weights for all rows. With `return_data=True`, the table also contains the family and
  the weight of each row. Until families exist
  ([number 27](pr-27-training-validation-test.md)), each function is its own family.
- **`cost_score` is a geometric mean**, so the averages over problems and families are
  averages of logarithms.
- **`missing` never increases.** Points that violate constraints and undefined function
  values are no improvement.

## Existing implementations

The licenses of the following projects would allow us to copy code. We don't recommend
it, because each score only needs a few lines once `get_solution_costs` and
`get_benchmark_data` exist. We read the code but did not run it.

- **[OptiProfiler](https://github.com/optiprofiler/optiprofiler)** (BSD, 3 clauses)
  calculates areas exactly and has tests for this. We adopt the idea to average over
  tolerances. We don't adopt two defaults: the profile ends shortly after the last jump
  of any optimizer, and scores are divided by the best score. Both make scores depend
  even more on the other optimizers.
- **[IOHinspector](https://github.com/IOHprofiler/IOHinspector)** (BSD, 3 clauses) has
  the best implementation of the area over the convergence curve that we found. It is
  exact, supports linear and logarithmic axes and has a clear rule for runs that end
  early, which we adopt. Its code is written for polars and its own data format. We
  suggest using it to calculate reference values for our tests.
- **[AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency)** (Apache 2.0)
  approximates the area with 100 points and is tied to its own set of problems.

## Done when

All three scores are tested on results written by hand, with unsolved problems, a run
that ended early, a run with an error, different numbers of repetitions, and merged
results in which one optimizer lacks a problem.

## Tests

In addition to the criteria above:

- Costs of 10, 100 and infinity for optimizer a, and 20, 10 and infinity for optimizer
  b, lead to a `profile_score` of 0.4105 and 0.5895. With `max_cost=1_000`, `cost_score`
  is 125.99 and 73.68.
- A run with costs of 1, 10 and 100 and missing shares of 1, `1e-7` and `1e-9` has a
  `convergence_score` of two thirds with `max_cost=1_000`.
- With one tolerance and one problem per family, `profile_score` is equal to the area
  under the lines of `profile_plot` with `line_shape="steps"`, `x_scale="log"` and
  `normalize_runtime=True`, up to `max_ratio` and divided by the length of the axis.
- A family with four problems has the same influence on each score as a family with one
  problem.
- `convergence_score` is approximately one minus the average of
  `log(cost) / log(max_cost)` over many tolerances between 1 and `precision`, if
  unsolved problems count as `max_cost`. With 700 tolerances, the difference was below
  0.001.
- `cost_score` and `convergence_score` do not change if an optimizer is removed and all
  solutions are known.
- If `fun` is multiplied by ten, `cost_score` is multiplied by ten and the other scores
  stay the same.
- Reference values for `convergence_score` can be calculated with `get_aocc_sample` from
  IOHinspector, using `scale_eval_log=True` and `stopped="carry_forward"`. We have not
  tried this. Store the values in the test instead of adding a dependency.
