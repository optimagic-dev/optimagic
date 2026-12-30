# 17. Repetitions

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

## Changes

Add `n_repetitions` and `seed`. Profiles and reports weight repetitions.

## Files

`benchmarking/`, `visualization/profile_plot.py`.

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
