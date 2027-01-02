# 26. Workers don't receive the history

**Needs:** nothing.

## Changes

Evaluate batches with a copy of the problem that has an empty history, see the
[EP](#ep04-parallel). This should be done before long benchmarks with parallel
optimizers.

## Files

`optimization/internal_optimization_problem.py`.

## Background

The complete history is part of the function that is sent to the workers, because
`batch_fun` passes a method of the problem. The measured times are in the
[EP](#ep04-parallel).

`InternalOptimizationProblem.with_new_history` already creates a copy with an empty
history.

## Be careful

- Workers currently write to the old logger. It has to stay in the copy until
  [number 10 of EP-05](../ep-05-plan/pr-10-switch-to-new-logger.md) is merged.
- The results of the workers have to be added to the original history and not to the
  copy.

## Done when

A test checks that the size of the pickled function does not depend on the length of the
history.
