# 29. Guide and scripts for developing algorithms

**Needs:** [22](pr-22-arguments-that-add-difficulties.md),
[27](pr-27-training-validation-test.md) and [28](pr-28-improvement-report.md).

## Changes

Add the [guide](#ep04-development-guide) on developing and tuning algorithms, an example
script that accepts or rejects a change, and the script that draws new problems from
S2MPJ. Repeat our experiment with two algorithms from optimagic and use it as example in
the guide.

## Files

`docs/source/how_to/how_to_develop_algorithms.ipynb`, `.tools/`.

## Examples

These should be part of the guide:

**For which functions is a new version better?** Developers don't know how long the
functions of their users take. They compare several durations. The optimizers only run
once:

```python
for duration in [1e-4, 1e-2, 1]:
    cost_model = om.timing.AutodiffCostModel(fun=duration, include_overhead=True)
    om.profile_plot(results, cost_model=cost_model)
```

Without overhead, the duration only changes the unit of the x-axis.

## Done when

The guide shows one complete example, from the written plan and tuning on the training
set to the final report. It covers all forms and signs of overfitting. The recommended
sizes and the rules of thumb are confirmed or changed based on the repeated experiment.
