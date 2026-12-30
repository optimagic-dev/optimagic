# 1. Fix errors in benchmark plots

**Needs:** nothing.

## Changes

Wall time is relative to the start of the optimization. Counting starts at one.
`profile_plot` works if nothing was solved. `NaN` does not erase curves. Integers are
accepted as precision. An algorithm without history does not stop `run_benchmark`.
Colors are the same in all plots. The documentation does not call performance profiles
data profiles. `"estimagic"` is deprecated.

## Files

`benchmarking/run_benchmark.py`, `benchmarking/process_benchmark_results.py`,
`benchmarking/get_benchmark_problems.py`, `visualization/profile_plot.py`,
`visualization/convergence_plot.py`, `how_to_benchmarking.ipynb`.

## Background

- `run_benchmark.py` stores `history.start_time` as wall time. These are values of
  `time.perf_counter()` and not durations, so an optimizer that runs later looks slower.
- Counting starts at zero in two places of `process_benchmark_results.py`:
  `np.arange(len(crit_hist))` for evaluations and `history.batches` for batches.
- `np.minimum.accumulate` turns everything after a `NaN` into `NaN`.
  `np.fmin.accumulate` ignores it.
- If no problem was solved, `_determine_alpha_grid` in `profile_plot.py` reads the last
  element of an empty array.

## Be careful

- [Number 12](pr-12-judging-results-and-cost-models.md) compares its profiles to the
  ones from this pull request. The corrected numbers are the reference for all later
  changes.

## Done when

There is one test per error. For wall time, the test runs the same two optimizers in
both orders.
