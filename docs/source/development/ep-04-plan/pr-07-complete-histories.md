# 7. Complete histories

**Needs:** nothing.

## Changes

All changes in the section on [complete histories](#ep04-histories), including the
overhead and the time for nonlinear constraints. Create an issue for prices of nonlinear
constraints.

## Files

`optimization/history.py`, `optimization/internal_optimization_problem.py`,
`optimization/multistart.py`, `parameters/nonlinear_constraints.py`,
`benchmarking/run_benchmark.py`.

## Background

**Batches**

An optimizer that works in parallel calls
`problem.batch_fun(x_list, n_cores, batch_size)`.

- `x_list` can be longer than `batch_size`. For example, `tranquilo_ls` with a batch
  size of eight submits up to 16 points at once.
- `n_cores` is the number of workers that are used. It only influences how long the
  optimization takes.
- `batch_size` is the number of cores for which the optimizer chose its points. If it is
  not passed, it is equal to `n_cores`. With `batch_size=8` and `n_cores=1`, tranquilo
  evaluates the same points as with eight cores.

`History.add_batch` splits `x_list` into groups of `batch_size` and stores the number of
the group in `History.batches`. This is what cost models need, so it stays as it is. We
considered storing what was submitted together instead. This is only useful if a cost
model can change the number of cores, and it can't.

## Be careful

- **Do not change `History.batches`.** `run_benchmark.py`, `History.fun_data` and
  `History.params_data` read it. If all points of a submission had the same number,
  `pounders` on one core would no longer count as serial, and most of its points would
  disappear from plots.
- **A numerical derivative is one entry**, even if it needed many calls of the function.
  It is a batch with one evaluation, also if `numdiff_options` contains several cores.
  Prices of derivatives are only determined by the cost model.
- **The overhead of a submission is stored once**, with its first evaluation. This is
  not the same as once per batch, because a submission can have several batches.
- **`_evaluate_fun_and_jac` with separate functions** stores the entry of `fun` and
  ignores the one of `jac`. This is why the time of the derivative is missing.
- **Failed evaluations:** An evaluation is failed if the function or its derivative
  raised an error, or if the function value or the derivative was not finite, see
  [number 38](pr-38-failed-evaluations.md). Until number 38 is merged, only errors and
  undefined derivatives can be marked, because nothing else is detected.

## Done when

Tests with slow functions check the durations for `fun`, `jac` and both together, on one
and several cores. An algorithm that sleeps between evaluations has the correct
overhead, and slow functions, constraints, callbacks and workers don't change it.

## Tests

In addition to the criteria above:

```python
def test_batches_are_done_at_the_same_time():
    history = History(Direction.MINIMIZE)
    history.add_entry(entry)
    history.add_batch([entry] * 10, batch_size=4)
    history.add_entry(entry)

    assert history.batches == [0] + [1] * 4 + [2] * 4 + [3] * 2 + [4]
```

- An algorithm that sleeps and then submits ten points with a batch size of four has the
  overhead only in the first of its three batches.
- Every algorithm that has the option `n_cores` runs with three cores, and its largest
  batch has at most three evaluations. In our test, all algorithms passed a batch size
  of three. We did not try the nevergrad algorithms. `neldermead_parallel`,
  `scipy_brute` and `scipy_differential_evolution` have no history until
  [number 4](pr-04-histories-for-all-algorithms.md) is merged.
- `tranquilo_ls(batch_size=4)` and `tranquilo_ls(n_cores=4)` evaluate the same points.
