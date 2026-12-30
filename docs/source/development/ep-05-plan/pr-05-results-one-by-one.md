# 5. Results of parallel evaluations one by one

**Needs:** [1](../ep-04-plan/pr-26-workers-without-history.md).

## Changes

Add `on_result` to all batch evaluators and to the protocol, as described in the
[EP](#ep05-batches). Increase the minimal version of joblib to 1.4.

## Files

`batch_evaluators.py`, `typing.py`, `optimization/internal_optimization_problem.py`,
`pyproject.toml`, `docs/source/reference/batch_evaluators.md`.

## Be careful

- Results can arrive in any order. The number of an evaluation, its batch and its batch
  size are known before the batch starts and must not depend on the order.

## Done when

For each batch evaluator, a test checks that `on_result` is called before the batch is
done, that the returned list has the right order, and what happens if an evaluation
raises an error. A custom batch evaluator without `on_result` still works.
