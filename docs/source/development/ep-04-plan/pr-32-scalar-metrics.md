# 32. Add scalar metrics

**Needs:** [12](pr-12-judging-results-and-cost-models.md), and [13](pr-13-budgets.md)
for the budget of each run.

## Changes

Add `profile_score`, `cost_score` and `convergence_score` as described in the section on
[scalar metrics](#ep04-scalar-metrics). The code in the EP is the core of each function.
It was tested on real results.

## Files

One new file in `benchmarking/`.

## Be careful

- **Costs above `max_cost` have to be infinite** before the scores are calculated.
  Otherwise, a problem that was solved after `max_cost` can count less than an unsolved
  one.
- **Problems that no optimizer solved** lead to `inf / inf` in `profile_score`. They
  stay in the average with zero points for everyone, as in a profile.
- **Repetitions in `profile_score`:** If the lowest cost of a problem was the lowest
  cost of a single run, one lucky run would make all other optimizers look worse, and
  more repetitions would make this more likely. Use the lowest median cost over the
  repetitions of an optimizer. Ratios below one are possible and give one point.
  `profile_plot` has to use the same rule, because the score is the area under this
  plot.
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

## Done when

All three scores are tested on results written by hand, with unsolved problems, a run
that stopped early, a run with an error and different numbers of repetitions.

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
  `log(cost) / log(max_cost)` over many tolerances between 1 and `y_precision`, if
  unsolved problems count as `max_cost`. With 700 tolerances, the difference was below
  0.001.
- `cost_score` and `convergence_score` do not change if an optimizer is removed and all
  solutions are known.
- If `fun` is multiplied by ten, `cost_score` is multiplied by ten and the other scores
  stay the same.
- Reference values for `convergence_score` can be calculated with `get_aocc_sample` from
  IOHinspector, using `scale_eval_log=True` and `stopped="carry_forward"`. We have not
  tried this. Store the values in the test instead of adding a dependency.
