# 10. Cost models in history plots

**Needs:** [9](pr-09-cost-models.md).

## Changes

`criterion_plot` and `params_plot` get the argument `cost_model` and the warning about
changed costs. The axis label comes from the cost model. `criterion_plot` also accepts a
[dictionary of cost models](#ep04-several-cost-models).

## Files

`visualization/history_plots.py`, `how_to_visualize_histories.ipynb`.

## Be careful

- **Keep one point per batch if evaluations were done in parallel**, as `fun_data` does
  today. Its value is the best one of the batch, and its cost is the largest one of the
  batch from `History.get_costs`.
- **`params_plot` only accepts one cost model.** It already has one line per parameter.

## Examples

How long does one optimization take with measured prices? `MyPrices` is defined in
[number 9](pr-09-cost-models.md):

```python
om.criterion_plot(
    {"lbfgsb": res_lbfgsb, "neldermead": res_neldermead},
    cost_model=MyPrices(fun=0.21, include_overhead=True),
)
```

## Done when

The warning is only shown if `cost_model` was not set and derivatives were used or a
batch has more than one evaluation. With `"fun_evaluations"`, plots are the same as
before. Plots from log files do not change.
[#547](https://github.com/optimagic-dev/optimagic/issues/547) can be closed when
[number 12](pr-12-judging-results-and-cost-models.md) is done as well.

## Tests

In addition to the criteria above:

- `pounders` with one core has as many points in the plot as evaluations.
- `tranquilo_ls(batch_size=8)` shows the warning, and `pounders` with one core does not.
- Two results and two cost models lead to four lines. A single result and two cost
  models lead to two lines that are named like the cost models.
