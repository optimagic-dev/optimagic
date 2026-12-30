# Draft of the benchmarking skill for EP-04

This document belongs to [EP-04](#ep04-skill). It contains a draft of the skill for
agents. It uses functions and arguments that are proposed there and don't exist yet. The
final version is written when they are implemented.

## `SKILL.md`

````markdown
---
name: optimagic-benchmarking
description: Benchmark numerical optimizers with optimagic. Use when comparing or choosing optimizers based on experiments, when interpreting or reporting benchmark results, and before changing, tuning or developing an optimization algorithm.
---

# Benchmarking optimizers with optimagic

A benchmark answers one question. Invalid benchmarks don't raise errors, so each step
has a condition for being finished.

**If the task changes, tunes or develops an algorithm, read
[algorithm-development.md](references/algorithm-development.md) before running
anything.** It limits which problems you may look at.

## 1. Write the plan

Write down, in a file next to the results:

- the question in one sentence,
- the benchmark sets and why they fit the question,
- the optimizers and the options that differ from their defaults,
- the cost model, `y_precision`, `max_cost` and `n_repetitions`.

Finished when each entry has a value and a reason. From now on, change an entry only if
the user agrees, and mention the change in the report.

Choosing values:

- **Sets:** match type, size and constraints of the user's problem. Use at least 20
  problems. Keep sets with very different sizes in separate analyses.
- **Cost model:** the default prices describe automatic differentiation. If users would
  have numerical derivatives, use `cost_model="numerical"`. By default, the time that the
  optimizers themselves need is ignored. If a function evaluation takes less than about a
  second, or if a new optimizer is evaluated, also use a cost model with
  `include_overhead=True` and set `fun` to the duration of an evaluation in seconds.
- **Repetitions:** at least 10 if an optimizer is random.
- **Fairness:** tune all optimizers or none.

## 2. Do a small run

```python
import optimagic as om

problems = om.get_benchmark_problems("example")
optimizers = {
    "lbfgsb": om.algos.scipy_lbfgsb,
    "nelder_mead": om.algos.scipy_neldermead,
}
results = om.run_benchmark(problems, optimizers, max_evaluations=200)
om.traceback_report(results)
```

Finished when every error is fixed or explained and you have an estimate of the duration
of the full run. Ask the user before starting a run that takes longer than 30 minutes.

## 3. Do the full run and save it

Call `results.save("<name>.pkl")` directly after `run_benchmark`. To add optimizers or
problems later, run only these and use `results.merge(new_results)`. A different plot,
tolerance or cost model never needs a new run.

Finished when the file exists and contains all planned combinations.

## 4. Analyze

Work with numbers: every plot returns its data with `return_data=True`.

1. `benchmark_summary`: Are there errors? Which optimizers used up their evaluations? For
   these, the share of solved problems is a lower bound.
2. The plot that fits the question:
   - share of solved problems: `profile_plot` with several values for `y_precision`
   - accuracy for a fixed budget: `accuracy_plot`
   - exactly two optimizers: `comparison_plot`
   - difficult problems: `solution_cost_plot`, then `convergence_plot` for single ones
3. Repeat the analysis with a second plausible cost model and a second tolerance.

A normalized profile only identifies the best optimizer. Compare the others in pairs.

Finished when you know whether the conclusion depends on the cost model, the tolerance
or a few problems. If a result is surprisingly good, look for an error first: uncounted
derivatives, different start points, exhausted budgets, violated constraints.

## 5. Report

State in this order: the answer, the evidence, what limits it, and the setup (plan,
versions, seeds, path of the results). Include failed runs and problems on which the
best optimizer is bad. Keep observations and explanations apart.

Finished when someone else could repeat the benchmark from the report.

## Documentation

- How to compare optimizers:
  https://optimagic.readthedocs.io/en/stable/how_to/how_to_benchmarking.html.md
- Contents and purpose of all benchmark sets:
  https://optimagic.readthedocs.io/en/stable/reference/benchmark_sets.html.md
- Profiles, cost models and tolerances explained:
  https://optimagic.readthedocs.io/en/stable/explanation/benchmarking.html.md
````

## `references/algorithm-development.md`

````markdown
# Changing, tuning or developing an algorithm

The goal is an algorithm that is better on functions nobody has looked at. An improvement
on the problems you work with is not evidence for this.

## Which problems you may use

| Task                    | Work with                             | Final check          |
| ----------------------- | ------------------------------------- | -------------------- |
| Tune a few options      | `split=["training", "validation"]`    | `split="test"`, once |
| Change or write code    | `split="training"`                    | validation, then test |

- Always pass `split` to `get_benchmark_problems`. Without it, you get test problems.
- For code changes, a script decides on the validation set and only returns "accepted"
  or "rejected". If the project has none, ask the user to set it up as described in the
  guide.
- The test set is used once, for the final version, after the user has agreed.
- If you have seen results for validation or test problems by accident, tell the user.

## Before the first change

1. Add to the plan: the smallest improvement that is worth the change, and the number of
   functions (not problems) in each split. With 15 test functions and four start points,
   only savings of about 30 percent can be detected.
2. Copy the current version as baseline, run it and save the results.
3. Start a list of attempts with the columns: number, change, expected effect, result on
   training, decision.

## For each change

1. Find a weakness in the training results with `solution_cost_plot` and
   `convergence_plot`.
2. Write the change and its expected effect into the list **before** running it.
3. Change one thing. Run it with the same start points and seeds as the baseline.
4. Compare to the baseline:

   ```python
   om.benchmarking.improvement_report(
       results, baseline="old", candidate="new", max_cost=1_000
   )
   ```

5. Check for overfitting. Keep the change only if it is still useful
   - without the two functions that improved most,
   - with new option values 20 percent larger and smaller,
   - at a second tolerance,
   - with `random_shift=True` in `get_benchmark_problems`.
6. Write the result into the list, also if the change is rejected.

The code must work without knowing the benchmark: use information from the optimization
problem at hand, and give a reason for each constant.

## Before you report

1. Remove each new part once. Delete it if the training result does not get worse.
2. Ask the user to approve the use of the test set. Use new seeds for this run, and the
   tolerances, budget and cost model from the plan.
3. Report the complete `improvement_report`, the number of attempts, the functions on
   which the new version is worse and an explanation of the improvement in two
   sentences. Report the test result even if it is disappointing.

If the confidence interval on the test set contains zero, the result is "no improvement
shown".

Details and a complete example:
https://optimagic.readthedocs.io/en/stable/how_to/how_to_develop_algorithms.html.md
````
