# 29. Guide and scripts for developing algorithms

**Needs:** [22](pr-22-arguments-that-add-difficulties.md),
[27](pr-27-training-validation-test.md) and [28](pr-28-improvement-report.md).

## Changes

Add the guide on developing and tuning algorithms, an example script that accepts or
rejects a change, and the script that draws new problems from S2MPJ. Repeat our
experiment with two algorithms from optimagic and use it as example in the guide. The
content of the guide is described below. The [EP](#ep04-documentation) explains why we
need it.

## Files

`docs/source/how_to/how_to_develop_algorithms.ipynb`, `.tools/`.

## Content of the guide

The guide is written for people who develop or tune algorithms, with or without agents.
Overfitting is its main topic. The division of the functions and the sizes are defined
in the section on [overfitting](#ep04-overfitting) of the EP. The guide explains them
with one example and adds the following advice.

### Overfitting is more than tuning options

A benchmark can be overfitted in several ways. The guide describes each of them and what
helps against it:

| **What is adapted to the benchmark?**                                                                        | **What helps?**                                                     |
| ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| **Options and code:** They are changed until the training problems are solved faster.                        | Entire functions are held out.                                      |
| **Ideas:** A developer looks at test problems and then has an idea that helps exactly there.                 | Only look at individual problems from the training set.             |
| **The way of judging:** The tolerance, budget, cost model or set with the best result is chosen.             | These are written down before the first run.                        |
| **Random numbers:** The best of several seeds is reported.                                                   | Final runs use new seeds and several repetitions.                   |
| **Special properties:** The algorithm profits from solutions at zero or one, or from the usual start points. | `random_shift=True` and additional start points.                    |
| **Selection of problems:** Problems with bad results are removed because they are "unusual".                 | Problems are only removed for reasons that don't depend on results. |
| **Known results:** Defaults are copied from an algorithm that was tuned on the same functions.               | The report states where the options come from.                      |

### Before the first change

1. **Write down the goal**: the type of problem, benchmark sets, tolerances, cost model,
   `max_cost` and the smallest improvement that would be worth the additional code.
1. **Check that the improvement can be detected** with the available number of
   functions. [Beiranvand, Hare and Lucet (2017)](https://arxiv.org/abs/1709.08242)
   recommend 100 or more problems for comparing two versions of the same algorithm. Our
   [table of sizes](#ep04-sizes) is more precise because it distinguishes functions from
   start points.
1. **Freeze the old version** as baseline and save its results. Always compare to this
   version and not only to the previous attempt. Otherwise, many small changes that are
   just noise look like progress.
1. **Make sure that the algorithm is correct.** Errors in an implementation often only
   make an algorithm slower. Unit tests of single steps find them, profiles don't.

### While developing

1. **Learn from single problems of the training set.** `solution_cost_plot` shows where
   the algorithm is slow and `convergence_plot` shows what happens there.
1. **State a reason before testing a change**: Why should it help, and for which
   problems? If it helps for other problems than expected, find out why before you keep
   it.
1. **Change one thing at a time**, and use the same start points and seeds for both
   versions.
1. **Prefer changes that help a little on many functions** over changes that help a lot
   on a few. `comparison_plot` shows the difference. As a check, remove the two
   functions with the largest improvement. The change should still be useful.
1. **Prefer options that don't have to be exact.** If the improvement disappears when an
   option is 20 percent larger or smaller, it is probably overfitted. For the same
   reason, prefer round numbers.
1. **Add as few options and special cases as possible.** Each one is another way to
   overfit.
1. **Look at the other tolerances and at the overhead.** Compare the versions with
   recorded overhead for several durations of a function evaluation. A change that saves
   evaluations can still make the algorithm slower for fast functions.
1. **Keep a list of all attempts**, including those that did not work. The number of
   attempts is needed to judge the final result, and nobody repeats a failed idea.

### At the end

1. **Simplify.** Remove each new part once and check on the training set whether the
   result gets worse. If not, the part is deleted.
1. **Use the test set once** and report the result for all three sets.
1. **Compare to the best alternatives**, not only to the old version. Tune them with the
   same effort or state that this was not done.
1. **Describe where the new version is worse.**
1. **Save the results and the script** with the pull request, so that the next change
   can be compared to them.

### Signs of overfitting

The guide ends with a list of warning signs. One of them is enough to stop and check:

- The improvement is much larger for training than for validation.
- Most of the improvement comes from one or two functions.
- It disappears with a slightly different tolerance, budget, option value or seed.
- It disappears if problems are shifted.
- There were many attempts since the last accepted change.
- Nobody can explain in two sentences why the change helps.

The numbers of 20 percent and two functions are rules of thumb. Check them when you
repeat our experiment with real algorithms.

(ep04-agent-rules)=

## Rules for development by agents

The guide also recommends rules for agents that develop algorithms. optimagic provides
the sets and the report. The program that runs an agent is not part of EP-04.

1. **The agent only works with the training set.** It can look at all functions, plots
   and results there.
1. **A script decides about changes.** It runs outside of the agent's environment and
   evaluates a proposed change on the validation set, with start points, shifts and
   seeds that the agent does not know. A change is accepted if the savings are larger
   than a minimum that was set in advance.
1. **The agent only gets "accepted" or "rejected".** The script records all attempts,
   and their number is reported with the final result.
1. **The test set is used once, for the final version.** The result is reported even if
   it is disappointing. If it leads to further changes, the next project needs new test
   functions.
1. **The final report contains all three rows** of `improvement_report`.
1. **Changes must be explainable.** The code must not contain names of functions or
   constants without a reason. As a check, a second agent gets a description of a few
   sentences and implements the change again. If the improvement disappears, it was
   probably overfitted. In the study of
   [Bertran, Roth and Wu (2026)](https://arxiv.org/abs/2606.11045), a similar check
   found all 38 cases of overfitting and raised six false alarms in 64 other cases.

**The test set is not secret.** It is part of a public package, and language models know
many of the functions. optimagic cannot prevent that an agent looks at them. The rules
have to be enforced by the environment in which the agent runs. Functions with which
many existing algorithms were developed are therefore only part of the training set. We
don't know everything that their developers used, so the test set mainly measures
overfitting of changes that are made from now on.

**Important claims need a stronger test.** For a new default algorithm or a publication,
new problems are drawn at random from the CUTEst problems in S2MPJ that are not part of
optimagic. This is done after the algorithm is finished. The solution does not have to
be known, because we can compare to the best value that was found. A script for this is
placed in `.tools`. S2MPJ is not a dependency of optimagic.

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
