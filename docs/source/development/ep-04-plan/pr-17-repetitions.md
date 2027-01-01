# 17. Repetitions

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

## Changes

Add `n_repetitions` and `seed`. Profiles and reports weight repetitions.

## Files

`benchmarking/`, `visualization/profile_plot.py`.

## Rules for repetitions

The EP states that each repetition counts as a share of a problem. Everything that
judges results follows from this:

- **Profiles:** Each of `k` repetitions adds `1 / k` problems. The lowest cost of a
  problem, by which costs are divided in a performance profile, is the lowest median
  cost over the repetitions of an optimizer. The lowest cost of a single run would let
  one lucky run make all other optimizers look worse.
- **Scores and `improvement_report`:** Average over the repetitions of an optimizer on a
  problem first, then over problems. For `cost_score` and `improvement_report`, this is
  the average of the logarithm of the cost, in which an unsolved repetition counts with
  the penalty. Both use the same rule, so the ratio of two scores stays the saving that
  the report shows.
- **`solution_cost_plot`** draws the median of the solved repetitions in a cell. This is
  only a way of drawing.

[Number 18](pr-18-solution-cost-plot.md), [28](pr-28-improvement-report.md),
[32](pr-32-scalar-metrics.md) and [37](pr-37-stopping-report.md) refer to these rules.
If one of them is merged first, it implements its part.

## Be careful

- **An option `seed` does not guarantee reproducible results.** The documentation of the
  pyswarms algorithms says that the seed only applies to the start positions. In our
  test, `pygad` also evaluated different points with the same seed. Fix this in the
  algorithms or list them with a reason.
- Algorithms that adapt to the batch size give different results on different numbers of
  cores. "Several cores" in the criteria above are the cores of `run_benchmark` and not
  those of the optimizer.

## Done when

The same seed leads to the same results, also if other optimizers are added or several
cores are used. Algorithms without seed run once. The weights are tested on a small
example.
