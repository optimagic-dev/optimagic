# 9. Cost models

**Needs:** [7](pr-07-complete-histories.md).

## Changes

Replace `CostModel` by the new base class, add `AutodiffCostModel` and
`NumdiffCostModel`. The new method `History.get_costs` calculates the cost of each
evaluation, with or without overhead.

## Files

`timing.py`, `optimization/history.py`.

## Background

The meaning of `History.batches` is explained in
[number 7](pr-07-complete-histories.md). The EP explains
[why cost models have no option for the number of cores](#ep04-parallel-costs).

**How the cost of each evaluation is calculated**

`History.get_costs(cost_model)` returns one number per evaluation. For each batch:

1. **Calculate the start.** It is the largest cost of the previous batch plus the
   overhead of all evaluations in this batch, if it is included.
1. **Add `batch_startup`** if the batch has more than one evaluation.
1. **Add the price of each evaluation.**

**Examples calculated by hand**, for ten evaluations that were submitted together and
`fun=1`:

| **Batch size** | **`batch_startup`** | **Costs**                       |
| -------------- | ------------------- | ------------------------------- |
| 1              | 0                   | `1, 2, 3, 4, 5, 6, 7, 8, 9, 10` |
| 4              | 0                   | `1, 1, 1, 1, 2, 2, 2, 2, 3, 3`  |
| 8              | 0.5                 | eight times `1.5`, then `3, 3`  |

`"fun_evaluations"` ignores batches: ten evaluations always cost ten. `CostModel` has no
option for this. Handle it inside `get_costs`, in the same way as `"walltime"`.

**Why overhead is not averaged over a run**

We recorded the time between evaluations for ten optimizers on 18 Moré-Wild problems
(scripts `overhead_measure.py`, `overhead_trend.py` and `overhead_noise.py` in the notes
of the EP). A case is one problem at one of the tolerances `1e-1`, `1e-3` and `1e-5`.

| **Optimizer**      | **Overhead per evaluation, last quarter of a run divided by first quarter** | **Cases in which the average changes the overhead of a solved problem by more than 20 percent** |
| ------------------ | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `scipy_neldermead` | 1.0                                                                         | 28%                                                                                             |
| `scipy_ls_trf`     | 1.0                                                                         | 30%                                                                                             |
| `nlopt_bobyqa`     | 1.0                                                                         | 45%                                                                                             |
| `pygmo_cmaes`      | 1.0                                                                         | 66%                                                                                             |
| `nag_pybobyqa`     | 1.2                                                                         | 47%                                                                                             |
| `scipy_lbfgsb`     | 1.3                                                                         | 44%                                                                                             |
| `bayes_opt`        | 2.1                                                                         | 86%                                                                                             |
| `nag_dfols`        | 2.4                                                                         | 65%                                                                                             |
| `pounders`         | 6.1                                                                         | 51%                                                                                             |
| `tranquilo_ls`     | 0.5                                                                         | 37%                                                                                             |

- For `bayes_opt`, the average doubles the overhead of a typical solved problem. In one
  of ten cases, it multiplies it by 8.
- Averages remove little noise, because costs are sums. The typical difference between
  two runs of the same optimization was 17 to 71 percent with recorded overhead and 13
  to 63 percent with averages, depending on the optimizer. The laptop ran other programs
  during the measurement, so these numbers are too high for a quiet computer.

## Be careful

- **Do not use `numdiff_options`.** `NumdiffCostModel` always assumes one core, also if
  the derivatives of the run were calculated on several cores.
- **Subclasses of users don't need the decorator `dataclass`.**
- **Overhead does not become cheaper with more cores.** It is added once per submission.
- **Do not average or smooth overhead.** `get_costs` uses `History.overhead` as it was
  recorded. The maintainer asked whether the differences between evaluations are only
  noise. They are not, see the table below.
- **`batch_startup` stands for all extra time of a batch**: starting the workers and
  evaluations that slow each other down. It is one number for all batches with more than
  one evaluation. It does not depend on the number of evaluations in the batch or on
  their prices. Say in the docstring how to measure it: the duration of a full batch
  minus the duration of one evaluation alone.
- **Docstring of `NumdiffCostModel`:** It only changes prices. If a run used closed form
  derivatives, the cost model assumes that numerical derivatives would have led to the
  same points. Say this, and that `use_closed_form_jac=False` shows what really happens.
- **The time of optimagic** for each evaluation is not part of any cost model. Say this
  in the docstring of `include_overhead`.

## Examples

**A closed form derivative that is cheaper than automatic differentiation.** The prices
were measured once for this problem:

```python
class MyPrices(CostModel):
    def gradient_cost(self, n_params: int) -> float:
        return 0.65


cost_model = MyPrices(fun=0.21, include_overhead=True)
```

**Central differences:**

```python
class CentralDifferences(CostModel):
    def gradient_cost(self, n_params: int) -> float:
        return self.fun * (2 * n_params + 1)
```

**Numerical derivatives on any number of cores**, including the time to start the
workers:

```python
@dataclass(frozen=True, kw_only=True)
class ParallelNumdiffCostModel(CostModel):
    n_cores: int

    def gradient_cost(self, n_params: int) -> float:
        n_rounds = math.ceil((n_params + 1) / self.n_cores)
        return self.batch_startup + self.fun * n_rounds
```

## Done when

Tests compare the costs of short histories to values calculated by hand: for each
predefined cost model, for gradients and Jacobians, alone and together with the
function, for batch sizes of one, two and many, with and without startup time and
overhead, and for a subclass written by a user that only defines the price of gradients.
Single evaluations have no startup time. A missing price raises an error that names it.

## Tests

In addition to the criteria above:

- The three examples in the table.
- **Eight gradients in one batch** with a batch size of eight, seven parameters and
  `NumdiffCostModel()` cost 8 each.
- `ParallelNumdiffCostModel(n_cores=4, batch_startup=0.5)` has a price of 3.5 for a
  gradient with ten parameters.
- **The old measures can be reproduced.** For `pounders`, `scipy_lbfgsb`,
  `scipy_neldermead` and `tranquilo_ls` with batch sizes of one, four and eight, use a
  cost model in which all prices are one. The costs are `History.batches` plus one.
- `"fun_evaluations"` counts ten evaluations with a batch size of four as ten.

We tried all of these with a prototype, and they passed.
