# 10. Cost models in history plots

**Needs:** [9](pr-09-cost-models.md).

## Changes

`criterion_plot` and `params_plot` get the argument `cost_model` and the warning about
changed costs. The axis label comes from the cost model. `criterion_plot` also accepts a
[dictionary of cost models](#ep04-several-cost-models).

## Files

`visualization/history_plots.py`, `how_to_visualize_histories.ipynb`.

## Be careful

- **One point per batch if evaluations were done in parallel**, as `fun_data` does for
  benchmark plots. Its value is the best one of the batch, and its cost is the largest
  one of the batch from `History.get_costs`. Today's `criterion_plot` does not do this:
  it shows one point per entry of the history. With `"fun_evaluations"`, which ignores
  batches, this stays the same.
- **`"fun_evaluations"` is not exactly the old plot.** The old plot counts every entry
  of the history, also if only a derivative was evaluated. This is an error: a run of
  `scipy_ls_trf` with 25 function evaluations and 18 derivatives is shown with 43
  evaluations. With `"fun_evaluations"`, such an entry costs nothing, so the plot gets
  shorter for optimizers that evaluate derivatives separately. It is listed as a
  [breaking change](#ep04-compat-cost-models).
- **Multistart:** [Number 36](pr-36-multistart-in-benchmarks.md) defines the costs of a
  combined history. Until then, `stack_multistart=True` keeps counting entries.
- **`params_plot` only accepts one cost model.** It already has one line per parameter.
- **A history with the same costs under all cost models gets one line** in
  `criterion_plot`, with its own name. This is the rule of the
  [EP](#ep04-several-cost-models). For example, a run of `nlopt_bobyqa` has the same
  costs with `"autodiff"` and `"numerical"`.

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
before for optimizers that never evaluate a derivative alone. Plots from log files do
not change. [#547](https://github.com/optimagic-dev/optimagic/issues/547) can be closed
when [number 12](pr-12-judging-results-and-cost-models.md) is done as well.

## Tests

In addition to the criteria above:

- `pounders` with one core has as many points in the plot as evaluations.
- `tranquilo_ls(batch_size=8)` shows the warning, and `pounders` with one core does not.
- Two results and two cost models lead to four lines. A single result and two cost
  models lead to two lines that are named like the cost models.
