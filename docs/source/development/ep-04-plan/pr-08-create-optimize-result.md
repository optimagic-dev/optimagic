# 8. One function for every `OptimizeResult`

**Needs:** nothing.

## Changes

Add `create_optimize_result` and use it in `minimize` and multistart. Add the field
`finished` and the internal variant of `minimize` that returns an unfinished result.

## Files

`optimization/process_results.py`, `optimization/optimize.py`,
`optimization/multistart.py`, `optimization/algorithm.py`,
`optimization/optimize_result.py`.

## Be careful

- `History` needs `solver_type` and the number of free parameters. `ProblemInfo`
  contains both, so that a history can be created from a log in
  [EP-05](../ep-05-plan/plan.md).
- #553 passes on the start parameters before they are corrected
  (`problem.static_result_fields` instead of `extra_fields`). Do not copy this.

## Done when

All existing tests pass. New tests check start parameters of each local optimization,
the signs for `maximize`, and that an optimization that fails after some evaluations
returns these evaluations. #553 can be closed.
