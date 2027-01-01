(eepbenchmarking)=

# EP-04: Benchmarking

```{eval-rst}
+------------+------------------------------------------------------------------+
| Author     | `Janos Gabler <https://github.com/janosg>`_                      |
+------------+------------------------------------------------------------------+
| Status     | Draft                                                            |
+------------+------------------------------------------------------------------+
| Type       | Standards Track                                                  |
+------------+------------------------------------------------------------------+
| Created    | 2026-12-28                                                       |
+------------+------------------------------------------------------------------+
| Resolution |                                                                  |
+------------+------------------------------------------------------------------+
```

## Abstract

optimagic can run many optimizers on sets of benchmark problems and compare them in
plots and reports. This proposal makes the comparisons fair, reusable and relevant for
more types of optimizers:

- **Cost models** answer which optimizer is best for a specific application. For
  example, a user knows that their function takes 2 milliseconds and wants to know which
  optimizer best balances few function evaluations and little time between them. The
  answer comes from a benchmark with cheap functions that only has to run once. We did
  not find this in any other library for benchmarking optimizers.
- **Benchmark sets** cover all types of optimizers in optimagic and the difficulties of
  practitioners, such as noise, jumps, kinks and undefined regions. Currently, all sets
  consist of unconstrained least-squares problems. The number of functions grows from 65
  to several hundred. They are implemented in Rust.
- **Training, validation and test functions** are separated permanently. This shows
  whether an improved algorithm is really better or only adapted to the benchmark, which
  is especially important if agents develop algorithms.
- **Benchmark results** are stored in one object that can be saved, loaded, merged and
  filtered. A new plot, another cost model or one more optimizer never requires running
  the other optimizers again.
- **Plots and reports** show clearly where a comparison is limited, for example because
  an optimizer ran out of evaluations. There are new plots for questions that we cannot
  answer today, and three [scalar metrics](#ep04-scalar-metrics) to rank optimizers.
- **Documentation** explains how to do good benchmarks. There are guides for comparing
  optimizers and for developing algorithms.

Some preliminary work is needed for this: complete optimization histories, one function
that creates every `OptimizeResult`, fixes in several algorithms, clear rules for
evaluations that fail, one batch evaluator for all parallel optimizers, and faster
parallel evaluations. A [separate plan](ep-04-plan/plan.md) divides the work into small
pull requests. All [breaking changes](#ep04-compatibility) are made before version
`0.6.0`.

The concepts come first. The preliminary work and the comparison with other projects
follow after the section on documentation. Each section ends with its breaking changes
and deprecations.

## Background

A benchmark runs several optimizers on several problems and records all evaluations. A
problem counts as solved at the first evaluation that achieves nearly all of the
possible improvement:

```
fun(x) <= fun(solution) + tolerance * (fun(start) - fun(solution))
```

With a tolerance of 0.001, the optimizer has to achieve 99.9 percent of the possible
improvement. What was spent until then is the cost of solving the problem.

[Moré and Wild (2009)](https://www.mcs.anl.gov/~wild/dfo/benchmarking/ceperf.pdf)
summarize these costs in two plots. Both show the share of solved problems on the
y-axis.

- **Performance profiles**, introduced by
  [Dolan and Moré (2002)](https://arxiv.org/abs/cs/0102001), divide the cost by the cost
  of the best optimizer on the same problem. They answer: How often is an optimizer the
  best one, and how much worse is it on the other problems?
- **Data profiles** divide the number of evaluations by `n + 1`, where `n` is the number
  of parameters. They answer: How many problems can be solved with a given budget? The
  number `n + 1` is what one gradient costs with forward differences.

optimagic draws performance profiles and profiles that are not normalized. We
[don't add data profiles](#ep04-data-profiles).

This proposal builds on the benchmarking section of [EP-02](#eeptyping), which is not
implemented yet. A first attempt
([#751](https://github.com/optimagic-dev/optimagic/pull/751)) will not be merged. Its
corrections and best ideas are part of this proposal.

(ep04-motivation)=

## Motivation

**Which optimizer is fastest for my function?** Some optimizers need few evaluations but
a lot of time to choose the next point. Others choose it quickly but need more
evaluations. Which one is better depends on how long the function takes. The following
table shows for how many problems each optimizer was the fastest:

| **Optimizer**  | **Only evaluations counted** | **Function takes 20 microseconds** | **2 milliseconds** | **20 milliseconds** |
| -------------- | ---------------------------- | ---------------------------------- | ------------------ | ------------------- |
| `nag_dfols`    | 45 percent                   | 4 percent                          | 43 percent         | 42 percent          |
| `scipy_ls_trf` | 28 percent                   | 92 percent                         | 47 percent         | 32 percent          |
| `pounders`     | 26 percent                   | 2 percent                          | 8 percent          | 21 percent          |
| `tranquilo_ls` | 17 percent                   | 0 percent                          | 0 percent          | 4 percent           |

If only evaluations are counted, `nag_dfols` looks best. A user whose function takes 20
microseconds should use `scipy_ls_trf`. With 2 milliseconds, both are about equally
good.

Each optimizer ran only once per problem. The last three columns were calculated
afterwards from the same results, with different [cost models](#ep04-cost-models). This
is not possible in optimagic today, and we did not find it in any other library for
benchmarking optimizers. The usual measures don't answer the question: the number of
evaluations ignores the time of the optimizer, and wall time measures little else,
because benchmark functions are cheap.

The numbers come from a prototype with 53 Moré-Wild problems, a tolerance of 0.001,
prices for numerical derivatives and the overhead recorded on one laptop. The first
column adds up to more than 100 percent because several optimizers can need the same
number of evaluations.

**Is my new algorithm better, or did I only adapt it to the benchmark?** If the same
problems are used to improve and to judge an algorithm, nobody can tell. This becomes
more important as agents start to develop algorithms.

**Which optimizer works for problems like mine?** All our benchmark problems are
least-squares problems without bounds or constraints, and nearly all are smooth. The
functions of our users are often noisy or have jumps. In our
[test](#ep04-difficulties-test), L-BFGS-B solved 96 percent of the original problems,
but none if noise or jumps were added. More than half of our algorithms are global
optimizers, and 39 of them need bounds. They cannot run on any of our sets.

**Can I trust the comparison?** Today, some comparisons are wrong. For example, L-BFGS-B
with numerical derivatives seems to be faster than NEWUOA on 91 percent of the problems.
If all function calls are counted, it is 44 percent. The problems we found are described
in the sections that solve them.

## Design goals

- **Record first, interpret later.** Running a benchmark records what happened. How this
  is judged is decided when a plot or report is created. This includes prices,
  tolerances, budgets and the selection of problems and optimizers. A run only sets two
  limits: plots cannot use a larger budget than the run had or a stricter tolerance than
  the precision at which it [ended](#ep04-budgets).
- **Runs are as short as possible.** A run collects what plots, reports and scores need
  with their default settings and ends as early as it can.
- **Results are never lost.** Results of several runs can be merged. An error in one
  optimization does not affect the others.
- **Fairness is ensured when results are evaluated, not while running.** A run does not
  have to treat all optimizers the same. Plots, reports and scores compare them with the
  same prices, budgets and tolerances. If a comparison reaches a limit, for example
  because some optimizers had smaller budgets, the plot says so but still shows as much
  as possible.
- **What counts as solved can be adjusted.** The rule follows the literature and is the
  same in all plots, reports and scores. Users can change the tolerances.
- **Results can be condensed into numbers.** A score turns all results of an optimizer
  into one number that can be used as target when an algorithm is improved.
- **Benchmark sets have a purpose.** Each set contains one type of problem and states
  what it is good for. Sets can be combined if more problems are needed.
- **Improvements are measured on unseen functions.** Problems that were used to develop
  or tune an algorithm cannot show how good it is.

**Not part of this proposal**

- Everything about log files. This is covered in [EP-05](#eeplogging). Its records and
  histories are implemented before the [benchmark results](#ep04-results) of this
  proposal, which build on them.
- Complete benchmarks in Rust. Only the benchmark functions are implemented in Rust.

**Postponed**

- Prices for the evaluation of nonlinear constraints. This proposal already
  [measures and stores](#ep04-constraint-time) their run time, so that prices can be
  added without changing the history. We create an issue for this when complete
  histories are implemented.
- Absolute tolerances and user-defined rules for what counts as solved. All tolerances
  are [relative to the error at the start](#ep04-tolerances). We add other rules when a
  real project needs them.

(ep04-compatibility)=

## Rules for breaking changes and deprecations

[#743](https://github.com/optimagic-dev/optimagic/pull/743) adds a policy for
deprecations to the contributor guide. For this proposal and [EP-05](#eeplogging), we
apply it as follows:

- **Arguments and options get a deprecation period.** If one is renamed or removed, the
  old one still works in version `0.6.0` and shows a `FutureWarning` that contains the
  new code. It is removed in version `0.7.0`.
- **We break compatibility directly** if the old behavior gives misleading results, or
  if we would have to keep a lot of old code or a dependency. The most important example
  is the new logger, which allows us to remove `sqlalchemy` right away. All breaking
  changes are made before version `0.6.0`.
- **Each section ends with its own list.** There are lists for
  [cost models](#ep04-compat-cost-models),
  [benchmark sets](#ep04-compat-benchmark-sets),
  [running benchmarks](#ep04-compat-running), [benchmark results](#ep04-compat-results),
  [what counts as solved](#ep04-compat-solved), [plots and reports](#ep04-compat-plots)
  and the [preliminary work](#ep04-compat-preliminary). The other sections only add new
  things.

(ep04-cost-models)=

## Cost models

A user knows that their function takes about 2 milliseconds and wants to know which
optimizer to use. With cost models, this is one line:

```python
cost_model = om.timing.AutodiffCostModel(fun=0.002, include_overhead=True)

om.profile_plot(results, cost_model=cost_model)
```

The benchmark itself uses cheap functions and only has to run once. The cost model then
calculates how long each optimization would have taken with the function of the user. It
replaces the duration of the evaluations and keeps the time that the optimizer needed
between them. As the [example above](#ep04-motivation) shows, this can change which
optimizer is best.

Other questions are answered with the same results and a different cost model:

| **Question**                                                                               | **Cost model**                                        |
| ------------------------------------------------------------------------------------------ | ----------------------------------------------------- |
| My function takes 2 milliseconds. Which optimizer is fastest?                              | `AutodiffCostModel(fun=0.002, include_overhead=True)` |
| I only have numerical derivatives. Is a derivative-free optimizer better?                  | `NumdiffCostModel()`                                  |
| Is it worth the effort to switch to automatic differentiation?                             | [both in one plot](#ep04-several-cost-models)         |
| I have numerical derivatives and eight cores. Does a derivative-free optimizer still help? | [custom prices](#ep04-custom-prices)                  |
| My new algorithm needs fewer evaluations but more time. When is it faster?                 | several values of `fun` with `include_overhead=True`  |

### Goals

1. **Solve the problems of wall time.** By default, results don't depend on the
   computer.
1. **Help to select, tune and develop algorithms.** An algorithm that needs fewer
   evaluations is not better if it needs even more time to choose them.
1. **Answer "what if" questions** without running the benchmark again.

### Current situation

`profile_plot`, `convergence_plot` and `rank_report` have the argument
`runtime_measure`, which can be `"n_evaluations"`, `"n_batches"` or `"walltime"`.
`criterion_plot` and `params_plot` always show the number of function evaluations.

There is an unused class `CostModel` in `optimagic.timing`. We reuse the name but not
the implementation.

**Problems**

- The number of evaluations ignores derivatives. A numerical gradient is one entry in
  the history, no matter how many function evaluations it needed. For a problem with ten
  parameters, L-BFGS-B called the function 89 times, but the history had 8 entries.
- Wall time is not useful for most benchmarks. Benchmark functions are cheap, so it
  mainly measures how fast the optimizer itself is. It is noisy, depends on the computer
  and is influenced by everything else that runs on it.
- An evaluation that is only a derivative counts as one function evaluation. The
  predefined cost models in `optimagic.timing` price it at zero, but no plot uses them.
- We cannot weigh the time that an optimizer itself needs against the evaluations it
  saves. The number of evaluations ignores this time, and wall time exaggerates it.
- We cannot answer any of the questions in the table above.

### Proposal

The cost of a run has two parts: the prices of all evaluations and the overhead, i.e.
the time that the optimizer itself needs between evaluations. A cost model determines
both.

- **`fun` is the assumed duration of one function evaluation in seconds.** It is a
  scenario and not a property of a benchmark problem. Benchmark functions stand in for
  the functions of users, so how long they take themselves does not matter. One value is
  therefore enough for all problems.
- **Overhead is not counted by default.** Together with the default `fun=1`, costs are
  the number of function evaluations or their equivalent.

`CostModel` is the common base class. It contains no rule for the prices of derivatives.
Each subclass is one such rule:

```python
@dataclass(frozen=True, kw_only=True)
class CostModel:
    fun: float = 1.0
    include_overhead: bool = False
    batch_startup: float = 0.0
    label: str | None = None

    def gradient_cost(self, n_params: int) -> float:
        raise NotImplementedError(
            f"{type(self).__name__} has no price for gradients. "
            "Define the method gradient_cost."
        )

    def jacobian_cost(self, n_params: int) -> float:
        raise NotImplementedError(
            f"{type(self).__name__} has no price for Jacobians. "
            "Define the method jacobian_cost."
        )

    def fun_and_gradient_cost(self, n_params: int) -> float:
        return self.gradient_cost(n_params)

    def fun_and_jacobian_cost(self, n_params: int) -> float:
        return self.jacobian_cost(n_params)


@dataclass(frozen=True, kw_only=True)
class AutodiffCostModel(CostModel):
    def gradient_cost(self, n_params: int) -> float:
        return self.fun * min(4, n_params)

    def jacobian_cost(self, n_params: int) -> float:
        return self.fun * n_params


@dataclass(frozen=True, kw_only=True)
class NumdiffCostModel(CostModel):
    def gradient_cost(self, n_params: int) -> float:
        return self.fun * (n_params + 1)

    def jacobian_cost(self, n_params: int) -> float:
        return self.fun * (n_params + 1)
```

- **Automatic differentiation** is the default. In practice, a gradient typically costs
  two to three function evaluations and at most six
  ([Baydin et al., 2018](https://arxiv.org/abs/1502.05767)). We use four, or `n` if
  there are fewer than four parameters. A Jacobian costs about one function evaluation
  per parameter
  ([lecture notes](https://cseweb.ucsd.edu/~tzli/cse291/sp2024/lectures/03_forward_mode.pdf)).
- **Numerical derivatives** are priced as forward differences. They need one function
  evaluation per parameter and one at the point itself.
- **Prices don't change the precision of derivatives.** If a run used closed form
  derivatives and is priced with `"numerical"`, we assume that numerical derivatives
  would have led to the same points. In our experience, the difference is small. It can
  become larger for strict tolerances and for functions with noise or jumps. The
  documentation of the cost models contains this warning. A run with
  `OptimizeOptions(..., use_closed_form_jac=False)` shows what an optimizer does with
  numerical derivatives.
- **Evaluating the function and its derivative together** costs as much as the
  derivative alone. The function value is a by-product of automatic differentiation, for
  example with `jax.value_and_grad`, and of numerical derivatives. Optimizers that
  evaluate both together therefore have an advantage over those that evaluate them one
  after the other. For other cases, `fun_and_gradient_cost` and `fun_and_jacobian_cost`
  can be overridden.
- **The number of parameters** is an argument of the methods, because prices depend on
  it. optimagic calls them with the number of free parameters of each problem. The same
  cost model can therefore be used for all problems.
- **The axis label** states the assumptions, for example "Seconds (10 ms per evaluation,
  including overhead)". Without overhead and with a price of one, it is "Function
  evaluations or equivalent". `label` replaces this text.

(ep04-custom-prices)=

**Users can write their own rules.** They only have to define the prices they need. For
example, this is enough to compare scalar optimizers if numerical gradients are
calculated on eight cores:

```python
class NumdiffEightCores(CostModel):
    def gradient_cost(self, n_params: int) -> float:
        return self.fun * math.ceil((n_params + 1) / 8)
```

If a missing price is needed, there is an error that names the method. It is raised when
results are plotted, so no benchmark run is lost. If we add prices for second
derivatives later, existing cost models continue to work.

The argument `cost_model` replaces `runtime_measure` in all plots and reports.
`runtime_measure` still works [until version `0.7.0`](#ep04-compat-cost-models). For
common cases, it can be a string:

| **Value**              | **Gradient** | **Jacobian** | **Together with the function** | **Use case**                                               |
| ---------------------- | ------------ | ------------ | ------------------------------ | ---------------------------------------------------------- |
| `"autodiff"` (default) | `min(4, n)`  | `n`          | same as the derivative         | derivatives from automatic differentiation                 |
| `"numerical"`          | `n + 1`      | `n + 1`      | same as the derivative         | derivatives from forward differences                       |
| `"fun_evaluations"`    | 0            | 0            | 1                              | derivatives are free; only compares optimizers of one type |

The first two stand for `AutodiffCostModel()` and `NumdiffCostModel()`. All three ignore
the overhead. `"fun_evaluations"` also ignores that evaluations were done in parallel.

**Wall time is removed from benchmark plots and reports.** It mainly measures the time
of the optimizer and of optimagic, because benchmark functions are cheap. A cost model
with `include_overhead=True` answers the question behind it: it keeps the measured time
of the optimizer and replaces the duration of the evaluations by the one of the user.
`runtime_measure="walltime"` still works
[until version `0.7.0`](#ep04-compat-cost-models).

**`criterion_plot` and `params_plot` also accept `"walltime"`.** They show one
optimization of a user's own function, so the measured time is what the user cares
about. It is the time since the start of the optimization, as recorded in the history.
It cannot be expressed as a `CostModel`, which assumes how long each evaluation takes.

The old value `"n_batches"` is not needed anymore, because all cost models except
`"fun_evaluations"` take into account that evaluations were done in parallel, see the
next section.

(ep04-parallel-costs)=

### Parallel evaluations

**Some optimizers evaluate several points at the same time.** Such a parallel optimizer
calls `problem.batch_fun` with a list of points and continues when it has all function
values. optimagic splits the list into **batches** with at most one evaluation per core
of the optimizer. For example, if an optimizer uses four cores and submits ten points,
there are two batches with four evaluations and one with two. The history already
contains this information in `History.batches`.

**Batches are calculated, not measured.** They follow from the submitted list and the
number of cores in the options of the optimizer. They don't depend on how many workers
really evaluated the points, so they are the same on every computer.

**The number of cores belongs to the optimizer and not to the cost model.** Users set it
in the options of the optimizer, for example `om.algos.tranquilo(batch_size=8)` or
`om.algos.pounders(n_cores=8)`. It determines the batches in the history, and every cost
model except `"fun_evaluations"` uses them. One plot can therefore compare tranquilo
with batch sizes of two, four and eight.

```{important}
**The cost model only changes how a run is counted.** It does not change which points an
optimizer evaluates. This is why we cannot calculate afterwards what a parallel
optimizer would have done with more cores.

For example, tranquilo fills up batches with additional points, because these
evaluations are free. With `acceptance_decider="classic_line_search"`, it also uses free
evaluations for a parallel line search. None of this happens if tranquilo runs with a
batch size of one. Parallel optimizers therefore have to run once for each number of
cores.
```

**These runs don't require more cores.** `run_benchmark` evaluates the points of a batch
one after the other, because starting workers would take longer than evaluating a
benchmark function. It does not change the options of the optimizer for this. It uses
[`batch_evaluator="sequential"`](#ep04-batch-evaluator), a public argument of
`minimize`. The optimizer still chooses its points for the number of cores in its
options, and the batches in the history are the same. This works for every parallel
optimizer, also for those that have no separate option for the batch size, such as
`pounders`. The argument `n_cores` of `run_benchmark` is only used to do several
optimizations at the same time.

**All evaluations in a batch have the same cost.** They start when the previous batch is
finished, and each of them has its own core. With the default prices, the ten
evaluations from the example have the costs 1, 1, 1, 1, 2, 2, 2, 2, 3 and 3.

- **`batch_startup` is the extra time of a batch in seconds**, compared to a single
  evaluation. It is added to each batch with more than one evaluation and is zero by
  default. It covers the time to start the workers and evaluations that slow each other
  down, for example because they share memory. Users measure it as the duration of a
  full batch minus the duration of one evaluation alone.
- **Serial optimizers are not affected by it**, so one plot can compare parallel and
  serial optimizers.
- **It matters for fast functions.** In a test with joblib and four cores, starting the
  workers took about 2 milliseconds. For a function that takes 2 milliseconds, four
  cores are then only about twice as fast as one.

**Numerical derivatives can also be calculated in parallel**, but this is not a batch of
the optimizer. The optimizer asks for one derivative, and the history has one entry for
it. `NumdiffCostModel` assumes that its function evaluations are done one after the
other. For parallel numerical derivatives, users write their own price, as in the
[example above](#ep04-custom-prices). No new run is needed, because the number of cores
for derivatives does not influence which points the optimizer chooses.

(ep04-several-cost-models)=

### Several cost models in one plot

`cost_model` can also be a dictionary. This shows how the costs of an optimizer change
under different assumptions, without running it again. The example asks whether L-BFGS-B
is still better than BOBYQA, which needs no derivatives, if its gradients are calculated
numerically:

```python
om.profile_plot(
    results.subset(optimizers=["scipy_lbfgsb", "nlopt_bobyqa"]),
    cost_model={
        "autodiff": om.timing.AutodiffCostModel(),
        "numerical, one core": om.timing.NumdiffCostModel(),
        "numerical, eight cores": NumdiffEightCores(),
    },
)
```

```{figure} ../_static/images/ep04_several_cost_models.svg
---
alt: Profile plot with three lines for L-BFGS-B, one per cost model, and one for
  BOBYQA
width: 100%
---
The example for the 54 Moré-Wild problems with a tolerance of `1e-4`.
```

With numerical derivatives on one core, `scipy_lbfgsb` is behind `nlopt_bobyqa` up to a
cost of about 120 function evaluations. With automatic differentiation or eight cores,
it is clearly ahead: at a cost of 100, it has solved 70 and 91 percent of the problems,
and `nlopt_bobyqa` 52 percent. Eight cores are better than automatic differentiation
here because all problems but one have at most 12 parameters. A numerical gradient then
costs as much as one or two function evaluations.

- **There is one line for each combination of optimizer and cost model**, for example
  "scipy_lbfgsb, autodiff".
- **An optimizer whose costs are the same under all cost models gets one line** with its
  name, like `nlopt_bobyqa` in the example. optimagic compares the costs after
  calculating them, so this also works for custom cost models.
- **In performance profiles, the lines influence each other.** Costs are divided by the
  lowest cost of all lines. An additional cost model can therefore change the other
  lines, just like an additional optimizer.
- **All cost models have to use the same unit.** If their axis labels differ, the axis
  label is "Cost".

This works in all benchmark plots and reports and in `criterion_plot`.

(ep04-overhead)=

### Overhead of the optimizer

Overhead differs a lot between optimizers. In a test with 10 parameters, L-BFGS-B needed
about 20 microseconds per evaluation and tranquilo about 8 milliseconds. For a function
that takes a minute, neither matters. For a function that takes 10 microseconds, almost
the entire run time of tranquilo is overhead.

The results contain how much time each optimizer needed. The cost model only determines
whether this time is counted.

The time that optimagic itself needs for each evaluation is not part of any cost model.
It is the same for all optimizers.

**By default, overhead is ignored.** This is a strong assumption, but it is easy to
explain and removes all noise. It is not neutral: it favors optimizers that need a lot
of time to choose the next point. The documentation says this wherever the default is
explained.

**With `include_overhead=True`**, the [recorded overhead](#ep04-record-overhead) is
added. `fun` has to be the duration of a function evaluation in seconds:

```python
cost_model = om.timing.AutodiffCostModel(fun=0.01, include_overhead=True)

om.profile_plot(results, cost_model=cost_model)
```

**Overhead is used as recorded.** It is not replaced by the average of the run, because
it changes during a run for some optimizers. In a test with ten optimizers, `pounders`
needed six times as much time per evaluation in the last quarter of a run as in the
first quarter, and `bayes_opt` twice as much. With averages, the cost of a point would
also depend on the evaluations after it.

Recorded overhead depends on the computer and on everything else that runs on it. On a
laptop that ran other programs at the same time, the overhead of two runs of the same
optimization differed by 17 to 71 percent, depending on the optimizer. Overhead should
therefore be measured with one core in `run_benchmark`, and all optimizers have to run
on the same computer. In contrast to wall time, only the overhead is noisy and not the
duration of the evaluations. Publications about new optimizers should always show
results with recorded overhead.

(ep04-history-plots)=

### History plots

`criterion_plot` and `params_plot` get the argument `cost_model` with the same default
as the benchmark plots. This changes the x-axis for all optimizations that use
derivatives or evaluate several points in parallel. In both cases, there is a warning if
`cost_model` was not set. The warning says what changed and that
`cost_model="fun_evaluations"` comes closest to the old plots.

**This also corrects an error.** The old plots count every entry of the history, also if
only a derivative was evaluated. For example, a run of `scipy_ls_trf` with 25 function
evaluations and 18 derivatives is shown with 43 evaluations. With `"fun_evaluations"`,
derivatives are free, so the lines of optimizers that evaluate derivatives separately
become shorter. Benchmark plots count in the same wrong way today and are corrected as
well.

Log files don't contain the type of an evaluation. Plots that are created from a log
file keep showing the number of function evaluations until [EP-05](#eeplogging) is
implemented.

(ep04-compat-cost-models)=

### Breaking changes and deprecations

**Deprecations**

| **Before**                             | **After**    | **Until version `0.7.0`** |
| -------------------------------------- | ------------ | ------------------------- |
| `runtime_measure` in plots and reports | `cost_model` | translated, see below     |

The values of `runtime_measure` are translated as follows:

- `"n_evaluations"` becomes `"fun_evaluations"`.
- `"n_batches"` becomes a cost model with the same prices that takes batches into
  account. Ten evaluations that were submitted by an optimizer with a batch size of four
  cost three, as today.
- `"walltime"` keeps working without a cost model and is removed together with
  `runtime_measure`. The warning shows how to use a cost model with
  `include_overhead=True` instead.

The plots stay the same with one exception: evaluations that are only derivatives are
[no longer counted](#ep04-history-plots). If both arguments are used, there is an error.

**Breaking changes**

| **Change**                                                                                                                | **Why there is no deprecation period**             |
| ------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Without `cost_model` or `runtime_measure`, all plots and reports include the costs of derivatives                         | the old numbers are misleading; there is a warning |
| In the same case, evaluations that were done in parallel are counted as parallel                                          | same reason                                        |
| Evaluations that are only derivatives are no longer counted as function evaluations, in history plots and benchmark plots | the old count is an error                          |
| `optimagic.timing.CostModel` and the predefined cost models in this module are replaced                                   | they are not used and not documented               |

The warning is only shown if derivatives were used or if evaluations were done in
parallel. It says what changed and how to get the old numbers.

(ep04-benchmark-sets)=

## Benchmark sets

A benchmark only tells us something about the kind of problems it contains. Our sets
contain almost only one kind: smooth least-squares problems without bounds or
constraints. This section proposes sets for all algorithms in optimagic and for the
difficulties that our users have.

### Current situation

**There are four sets with 65 different functions in total:**

| **Set**            | **Problems** | **Functions** | **Parameters**        | **Source**                                                                                      |
| ------------------ | ------------ | ------------- | --------------------- | ----------------------------------------------------------------------------------------------- |
| `"more_wild"`      | 54           | 22            | 2 to 12, one with 100 | [Moré and Wild (2009)](https://www.mcs.anl.gov/~wild/dfo/benchmarking/ceperf.pdf)               |
| `"cartis_roberts"` | 60           | 47            | 25 to 120             | [Cartis and Roberts (2019)](https://arxiv.org/abs/1710.11005)                                   |
| `"example"`        | 10           | 10            | 2 to 8                | selected from `"more_wild"`                                                                     |
| `"estimagic"`      | 32           | 16            | 2 to 100              | selected from both sets; three problems are evaluated at rounded parameters, so they have jumps |

**A problem is a nested dictionary** that contains the function, the start parameters
and the solution. `get_benchmark_problems` can add noise and bad scaling to our own
problems. Both are controlled by dictionaries with options.

**[EP-02](#eeptyping) decided to change this**, but is not implemented yet:

- Problems become objects of the class `BenchmarkProblem`, with a function, start
  parameters and a solution.
- Noise and scaling are added with the arguments `noise` and `scaling`. Each can be
  `False`, `True` or an object that controls the details. There is a small base class
  for each, `BenchmarkNoise` and `BenchmarkScaler`, and users can write their own
  subclasses.

**[#751](https://github.com/optimagic-dev/optimagic/pull/751) was a first attempt to
implement EP-02.** Its most important idea is to distinguish between functions and
problems. The Rosenbrock function is a `BenchmarkFunction`. Together with the start
parameters `[-1.2, 1]`, it becomes a `BenchmarkProblem`. The reason is that one function
is often used in several problems. Of the 22 functions in `"more_wild"`, 13 have a good
and a bad start point, and six are used with several numbers of parameters.

**Things we want to keep**

- **Access by name.** Problems are selected, filtered and combined by their names, as in
  a dictionary.
- **Noise and scaling as arguments with small base classes.** The same problem can be
  solved with and without a difficulty, so its effect is visible. New difficulties can
  be added in the same way.
- **The separation of functions and problems from #751.** We need it to draw new start
  points and to hold out [entire functions](#ep04-overfitting).
- **What #751 stores about functions and solutions:** closed form derivatives for each
  type of optimizer, the supported numbers of parameters, and whether a solution is
  exact or only the best one that is known.

**Problems**

1. **Most algorithms cannot be tested on the problems they were made for.** 56 of our 92
   algorithms are global optimizers. 39 of them need bounds and cannot run on any set.
   There is no likelihood function for `bhhh` and no problem with constraints for the
   ten algorithms that support nonlinear ones.
1. **Typical difficulties of our users are missing**, although they change which
   optimizer is best, see the table below.
1. **There are too few functions.** With 65 functions, small improvements cannot be
   distinguished from chance, especially if some functions are held out for a test.
1. **Errors stay unnoticed.** When we compared all functions with their original
   definitions, 24 of the 60 problems in `"cartis_roberts"` were wrong. 23 problems are
   not marked as least-squares problems. `minimize` fails for them, and benchmarks
   silently count them as not solved.
1. **Results become incomparable without notice.** After such a correction, a problem
   has the same name but a different function. Nothing prevents users from combining old
   and new results.
1. **Own functions are second-class.** Noise and scaling can only be added to our own
   problems.
1. **The purpose of a set is not clear.** `"estimagic"` mixes problems of very different
   sizes and with different difficulties. It is not documented what it is good for.

(ep04-difficulties-test)=

**How much do difficulties matter?** We ran six optimizers on 24 small problems, first
without and then with a difficulty. The table shows the share of solved problems:

| **Difficulty**                        | **L-BFGS-B** | **SLSQP** | **BOBYQA** | **COBYLA** | **Nelder-Mead** | **Powell** |
| ------------------------------------- | ------------ | --------- | ---------- | ---------- | --------------- | ---------- |
| none                                  | 96%          | 96%       | 96%        | 79%        | 92%             | 71%        |
| parameters have different magnitudes  | 92%          | 96%       | 96%        | 25%        | 92%             | 71%        |
| noise                                 | 0%           | 4%        | 58%        | 54%        | 71%             | 67%        |
| jumps                                 | 0%           | 0%        | 58%        | 54%        | 75%             | 71%        |
| kinks                                 | 62%          | 71%       | 58%        | 46%        | 46%             | 67%        |
| undefined on one side of the solution | 96%          | 71%       | 88%        | 79%        | 92%             | 71%        |

L-BFGS-B and SLSQP with numerical derivatives are among the best optimizers without
difficulties, but almost useless with noise or jumps. With kinks, four of the six
optimizers lose at least a third of the problems they solved before. Only the first
three rows can be reproduced with our current sets.

The problems are from `"more_wild"` and have residuals of zero at the solution. The
tolerance was 0.001 and the maximum number of evaluations `100 * (n + 1)`. Noise and
jumps had a size of 0.01 in each residual. For kinks, we minimized the sum of absolute
residuals with a tolerance of 0.03. This requires about the same accuracy: if all
residuals become 30 times smaller, their sum of squares becomes 1,000 times smaller.

### Goals

1. **Cover all algorithms.** Each algorithm in optimagic can be tested on problems it
   was made for.
1. **Be realistic.** Each practical difficulty for which optimagic has a solution, or
   could have one, is part of at least one benchmark.
1. **Lead to reliable conclusions.** There are enough problems to distinguish
   algorithms, and enough functions to hold some of them out while an algorithm is
   developed.
1. **Build on the literature.** Problems and best practices are taken from there
   whenever possible.
1. **Be correct.** Functions agree with their original definition, and solutions are
   checked.
1. **Stay comparable.** A name always stands for the same problem, also in later
   versions.
1. **Be fast.** A set can be used on a laptop, also by an agent that repeats the
   benchmark hundreds of times.
1. **Treat own problems equally.** Users can do everything with their own functions that
   they can do with ours.

**Two of these goals conflict:** the literature contains few problems with the
difficulties of our users. We solve this with a clear order. If a difficulty can be
added to functions from the literature, we do that. We only write own functions if this
is not possible or not realistic enough.

(ep04-proposed-sets)=

### Proposed sets

A set is defined by the type of problem and its size. `small` means fewer than 25
parameters, `large` means 25 to about 150. Types with few functions are not divided by
size. The last column shows how many different functions the sources contain.

| **Set**                                                              | **Content**                                                   | **Source**           | **Available functions**           |
| -------------------------------------------------------------------- | ------------------------------------------------------------- | -------------------- | --------------------------------- |
| `"least_squares_small"`, `"least_squares_large"`                     | smooth least-squares problems                                 | current sets, CUTEst | 180                               |
| `"least_squares_bounded"`                                            | least-squares problems whose solution changes due to bounds   | CUTEst               | 40                                |
| `"least_squares_global"`                                             | least-squares problems with several local minima, with bounds | current sets, CUTEst | 18 in our sets, more in CUTEst    |
| `"scalar_small"`, `"scalar_large"`                                   | smooth functions that are not least-squares                   | CUTEst               | 55                                |
| `"scalar_bounded"`                                                   | other functions whose solution changes due to bounds          | CUTEst               | 50                                |
| `"linear_constraints"`                                               | problems whose solution changes due to linear constraints     | CUTEst               | 95                                |
| `"nonlinear_constraints"`                                            | problems whose solution changes due to nonlinear constraints  | CUTEst               | 215                               |
| `"global_small"`, `"global_large"`                                   | functions with many local minima or other difficulties        | BBOB, SciPy          | 130 with three or more parameters |
| `"likelihood_small"`, `"likelihood_large"`                           | likelihood functions of common statistical models             | #722                 | 19 models, 40 planned             |
| `"likelihood_misspecified_small"`, `"likelihood_misspecified_large"` | the same models with data that violate their assumptions      | #722                 | same models                       |
| `"likelihood_constrained"`                                           | models whose parameters are probabilities or covariances      | #722                 | same models                       |
| `"simulated_moments"`                                                | models estimated with simulated moments; jumps and kinks      | models from #722     | same models                       |
| `"kinks_small"`, `"kinks_large"`                                     | sums of absolute values                                       | least-squares sets   | 180                               |
| `"undefined_regions"`                                                | functions that cannot be evaluated everywhere                 | own functions        | about 20 planned                  |

The numbers for CUTEst are estimates. We counted all problems with at most 150
parameters in [S2MPJ](https://github.com/GrattonToint/S2MPJ) and treated problems with
similar names as one function. Systems of nonlinear equations count as least-squares
problems. Not all functions will meet [our criteria](#ep04-selection).

- **`"more_wild"` and `"cartis_roberts"` keep their problems**, because they are used in
  the literature. Their problems are also part of the new sets. Names of problems are
  unique in optimagic, so a problem is never counted twice if sets are combined.
- **Seven Cartis-Roberts problems stay without their bounds.** They have bounds in
  CUTEst that we store but don't use. All solutions satisfy them, so they don't meet our
  [criterion](#ep04-selection) for problems with bounds. This answers
  [#763](https://github.com/optimagic-dev/optimagic/issues/763).
- **`"example"` stays** for tutorials. **`"estimagic"` is deprecated**, because sets can
  be combined.
- **Bounded least-squares problems have their own set**, because least-squares
  optimizers cannot use other functions. Six of our seven least-squares optimizers
  support bounds.
- **There are two sets with constraints**, because optimagic handles them differently.
  Only ten algorithms support nonlinear constraints. Linear constraints are converted by
  changing the parameters, so they also work with other algorithms.
- **The conversion only works for few constraints.** A problem can have at most as many
  linear constraints as parameters, and each bound on a parameter that is part of a
  constraint counts as one. Many CUTEst problems with linear constraints have bounds on
  all parameters and exceed this limit. We did not count them. We include them anyway.
  Today, they fail for every algorithm and count as unsolved. They become useful when
  optimagic passes linear constraints directly to the algorithms that support them. This
  is planned, but not part of this proposal.

#### CUTEst

[CUTEst](https://github.com/ralna/SIF) is the most widely used collection of test
problems. [Gratton and Toint (2024)](https://arxiv.org/abs/2407.07812) translated about
1,100 of them to Python in S2MPJ. We use nearly all functions that meet our criteria and
not a small selection, because the number of functions
[limits what a benchmark can show](#ep04-sizes). Coding agents make this feasible: they
translate the functions, and the result can be checked automatically against the
original.

#### Global optimization

- **BBOB** is the standard set for global optimizers. It belongs to the
  [COCO platform](https://arxiv.org/abs/1605.03560) and contains 24 functions that work
  with two or more parameters. All have bounds and a known minimum.
- **SciPy's benchmarks** contain 213 functions with bounds and known minima. They are
  easy to translate, because they are already written in Python. Their weakness is their
  size: 161 of them have two parameters by default. We mainly use the 72 functions that
  work with any number of parameters and the 32 with at least three.
- **At most a quarter of the problems in `"global_small"` have two parameters.**
  `"global_large"` contains functions with 25 or more. With two parameters, even a grid
  search looks good. With three to five, it no longer does.
- **The solution is not in the center of the bounds.** Many global optimizers search
  there more often than elsewhere. In a study of 90 evolutionary algorithms, 47 had this
  bias ([Kudela, 2023](https://arxiv.org/abs/2301.01984)). SciPy's functions reward it:
  for 35 percent of the 102 functions we checked, the solution is exactly in the center.
  An "optimizer" that only evaluates the center would solve 45 percent.
- **We therefore shrink the bounds** of functions from SciPy and CUTEst once, such that
  the solution is at a random position. It stays the solution, because the new region is
  a part of the old one. The center then only solves 5 percent. The disadvantage is that
  the regions get smaller. On average, a parameter keeps 60 percent of its range. For
  BBOB, this is not necessary, because its solutions are drawn at random.
- **New start points are not enough for global optimizers**, because most of them ignore
  the start point. In the global sets, each additional start point from `n_start_points`
  therefore comes with its own bounds. They are shrunk in the same way with other random
  numbers. For BBOB functions, the position of the solution is drawn again, as in the
  instances of BBOB.
- **Start points are drawn inside the bounds.** The functions from SciPy and BBOB have
  no start points. We draw one for each problem, once, and store it. An additional start
  point is drawn inside its own bounds.
- **Local optimizers take part with multistart.** The fair comparison for a global
  optimizer is a local optimizer with multistart, in which
  [all evaluations are counted](#ep04-multistart).

#### Likelihood functions

We did not find a collection of likelihood functions for testing optimizers.
[#722](https://github.com/optimagic-dev/optimagic/pull/722) shows that we can create
one: it contains 19 textbook models, such as probit, Tobit or mixed logit, with
simulated data and checked solutions. We add them and about 20 more.

- **More models are better than more data sets.** We compared four optimizers on all 116
  data sets in #722. Showing that one of them needs 20 percent fewer evaluations than
  another requires 36 to 107 models with one data set each. With four data sets each, it
  still requires 19 to 81 models.
- **Simulated data have advantages over real data:** the true parameters are known,
  sample size and violated assumptions can be chosen, and there are no licenses for
  data.

**`"likelihood_constrained"` covers the constraints that only optimagic has.** Examples
are the weights in a mixture model, which are probabilities, a covariance matrix, or the
thresholds in an ordered probit model, which have to increase. #722 avoids them by
rewriting the models, for example with a Cholesky decomposition. In this set, the models
keep their natural parameters, and the constraints are passed to optimagic.

#### Simulated moments

Estimation with simulated moments is one of the main applications of optimagic, and one
of the most difficult for optimizers. There is no collection of such problems either. We
use the models from #722, because they already contain code that simulates data.

- **Jumps and kinks arise naturally.** In a simulated probit model, each person makes a
  yes-or-no decision. The share of "yes" changes in steps. In a prototype with 1,000
  persons, the function had only 16 different values on a line with 2,001 points, and
  L-BFGS-B did not move from its start point. In a Tobit model, outcomes are cut off at
  zero, which leads to kinks.
- **The solution is known.** The moments that have to be matched are simulated with the
  true parameters and the same random numbers. The minimum is therefore exactly zero at
  the true parameters. In practice, the minimum is rarely zero, but then nobody knows
  where it is.

#### Kinks

Kinks cannot be added to an arbitrary function, but they can be created from
least-squares functions. Instead of the squared residuals, we add up their absolute
values. Moré and Wild (2009) derive their non-smooth problems in the same way.

- **This is cheap.** One small class, `SumOfAbsoluteValues`, converts any least-squares
  function. No function has to be written or translated.
- **Kinks at the solution are intended.** They are typical for sums of absolute values,
  for example in a median regression, and they are what makes these problems difficult.
  When we moved the kinks away from the solution, L-BFGS-B solved 92 percent of the
  problems from our test.
- **Not all residuals should be zero at the solution.** This is the case for 43 of our
  65 functions, but rare in practice. At least a third of the functions in these sets
  have other residuals.
- **The absolute value can be smoothed.** With the option `smoothing`, `abs(r)` becomes
  `sqrt(r**2 + smoothing**2) - smoothing`. This helps to calculate solutions: we start
  with a smooth problem and reduce `smoothing` step by step. As a check, we solve an
  equivalent smooth problem with constraints.
- **Smoothing may also be a solution for users.** When L-BFGS-B got a smoothed function,
  it solved 96 instead of 62 percent of the problems, judged by the original function.
  This is too optimistic, because smoothing does not move the solution if all residuals
  are zero. The new sets make it possible to study this.

(ep04-difficulties)=

### Difficulties from practice

This is how each concern of our users becomes part of a benchmark:

| **Concern**                                      | **What optimagic offers**                   | **How we test it**                                              |
| ------------------------------------------------ | ------------------------------------------- | --------------------------------------------------------------- |
| Parameters have very different magnitudes        | `scaling`                                   | argument `scaling` (EP-02)                                      |
| The function is noisy                            | optimizers for noisy functions              | argument `noise` (EP-02)                                        |
| The function has jumps or flat regions           | optimizers without derivatives              | **new** argument `jumps`, `"simulated_moments"`                 |
| The function has kinks                           | optimizers without derivatives              | `"kinks_small"`, `"kinks_large"`, `"simulated_moments"`         |
| The function is undefined in some regions        | `error_handling`, some optimizers           | **new** argument `undefined_regions`, set `"undefined_regions"` |
| The start parameters are bad                     | `multistart`, global optimizers             | **new** argument `n_start_points`                               |
| There are several local minima                   | `multistart`, global optimizers             | `"global_*"`, `"least_squares_global"`                          |
| Parameters have bounds or constraints            | `bounds`, `constraints`                     | `"*_bounded"`, `"*_constraints"`, `"likelihood_constrained"`    |
| The statistical model is wrong                   | several optimizers for likelihood functions | `"likelihood_misspecified_*"`                                   |
| Some parameters hardly change the function value | nothing specific so far                     | about half of the problems in `"more_wild"`                     |
| The function is slow; many cores are available   | parallel optimizers                         | [cost models](#ep04-cost-models)                                |
| There are no closed form derivatives             | numerical derivatives                       | [cost models](#ep04-cost-models)                                |

**Arguments are the first choice.** They add one difficulty to all problems of a set,
and everything else stays the same.
[OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf) (Huang, Ragonneau
and Zhang, 2026) uses the same approach. **A separate set is needed** in three cases:

- **The difficulty changes the solution.** If we add bounds or constraints that matter
  to an existing problem, we no longer know its solution.
- **It is a property of the function**, such as kinks or local minima.
- **The difficulty of the added version cannot be controlled.** The size of noise or
  jumps can be adjusted until a problem is difficult but still solvable. This does not
  work for undefined regions. In our [test](#ep04-difficulties-test), a region with a
  straight boundary made little difference for five of six optimizers, and other regions
  would make a problem unsolvable. The set `"undefined_regions"` contains problems that
  were chosen by hand, with curved boundaries, narrow paths to the solution and
  functions that explode near the boundary. The literature calls such regions hidden
  constraints ([Le Digabel and Wild, 2015](https://arxiv.org/abs/1505.07881)), and
  [SOLAR](https://arxiv.org/abs/2406.00140) contains realistic examples.

#### New arguments

`jumps` and `undefined_regions` work like `noise` and `scaling` in EP-02: `False` is the
default, `True` selects a standard version, and an object gives full control.

```python
problems = om.get_benchmark_problems(
    "least_squares_small",
    jumps=om.benchmarking.RoundedValues(step_size=0.01),
    undefined_regions=om.benchmarking.HalfSpaceUndefinedRegions(distance=0.1),
    n_start_points=4,
)
```

- **`jumps`** rounds the function value or each residual. The same happens in
  simulations: the share of 1,000 simulated persons can only be a multiple of 0.001. The
  alternative is to round the parameters.
- **`undefined_regions`** makes the function return `NaN` behind a plane or inside of
  several balls. The plane lies behind the solution, as seen from the start parameters.
- **What an optimizer receives at an undefined point** is described in the section on
  [failed evaluations](#ep04-failed-evaluations). If it declares that it can cope, it
  gets a signal. Otherwise, `error_handling` decides. Its default in benchmarks is
  `"raise"`, as in `minimize`. Such a run ends with an error and is judged by the
  evaluations before it. `OptimizeOptions(..., error_handling="continue")` uses the
  penalty instead. It is the baseline that an optimizer with its own solution has to
  beat.
- **`n_start_points=4`** repeats each problem with three additional start points. The
  first one is always the one from the literature. The others are
  [drawn around it](#ep04-start-points). Problems with a good and a bad start point have
  separate regions, so a bad start point stays bad. More start points make a comparison
  more precise, but they do not replace [more functions](#ep04-sizes).

Both arguments have a small base class, `BenchmarkJumps` and
`BenchmarkUndefinedRegions`, so users can write their own versions.

- **The known solution stays valid.** Undefined regions contain neither the start
  parameters nor the solution, and jumps don't change the function value at the
  solution. Both need the parameters at the solution. They are known for 91 of our 114
  problems. The others are left out, and a warning lists them. In some least-squares
  problems, rounding can make other points slightly better than the solution. It is then
  only marked as the best known one.
- **Undefined regions are checked for every problem**, also if a user wrote the class.
  Our two classes cannot contain the start parameters or the solution, because their
  regions are placed relative to both. For other classes, `get_benchmark_problems`
  raises an error that names the problem if the solution or the original start
  parameters are undefined.
- **Only noise is removed when results are judged.** Jumps and undefined regions are
  part of the problem.
- **All arguments can be combined**, also for problems with bounds, linear constraints
  and nonlinear constraints. `scaling` and [`random_shift`](#ep04-random-shift) convert
  them together with the parameters, see [below](#ep04-scaling-constraints).
- **Names show what was added.** With noise, `rosenbrock_good_start` becomes
  `rosenbrock_good_start_with_noise`. Today, both have the same name, so one of them is
  lost if the dictionaries are combined. With different names, a benchmark can contain
  the same problem with and without a difficulty.
- **The suffix lists all added difficulties** in the order in which they are applied:
  `shift`, `scaling`, `undefined_regions`, `jumps`, `noise`. They are joined by `_and_`,
  for example `rosenbrock_good_start_with_scaling_and_noise`.
- **Additional start points end with `_draw_2`, `_draw_3` and so on**, for example
  `rosenbrock_good_start_draw_2`. A number alone would look like a part of the name, as
  in `penalty_2` or `chebyquad_6`. The suffix for difficulties comes after it.
- **Users can choose the suffix.** Two settings of the same difficulty would get the
  same name. The argument `suffix` of `get_benchmark_problems` replaces the automatic
  suffix: with `suffix="strong_noise"`, the problem is called
  `rosenbrock_good_start_strong_noise`. It also keeps names short if many difficulties
  are combined.
- **Problems and results can be renamed later**, with
  [`problems.rename`](#ep04-own-problems) and
  [`results.rename_problems`](#ep04-results).

(ep04-start-points)=

**How additional start points are drawn**

- **The region is a box.** Each parameter differs from its start value `x` by at most
  `0.5 * max(abs(x), 1)`. The box is cut off at the bounds.
- **The box is halved where function values explode.** In our test, the box was fine for
  90 of our 114 problems. For the other 24, a typical point in it was more than 100
  times worse than the start point, in one case by a factor of `1e44`. For such
  problems, the box is halved until the median function value of 20 random points is at
  most 100 times the value at the start parameters. This is done once, when a problem is
  added, and the result is stored in `start_region`.
- **Points are drawn uniformly**, independently for each parameter.
- **A point only depends on `seed`, the name of the problem and its own number.**
  `n_start_points=8` therefore contains the problems of `n_start_points=4`.
- **A point that cannot be used is drawn again**, at most 100 times. This is the case if
  the function value is not finite or if the point lies in an undefined region. Our own
  undefined regions never reject a point, so the start points are the same with and
  without them.
- **The numbers are proposals:** the size of the box, the 20 points, the median instead
  of the largest value, and the factor of 100. They can be changed when this is
  implemented, based on experiments.

**Why not a small distance?** OptiProfiler moves the start point by 0.1 percent of
`max(1, norm(x))` in a random direction. For 88 percent of our problems, this changes
the function value by less than one percent. Such points are almost the original one.
They do not protect against algorithms that were tuned for the usual start points.

(ep04-seeds)=

**Random numbers:** `get_benchmark_problems` and `run_benchmark` have the argument
`seed`. As in other functions of optimagic, it can be a number, a
`numpy.random.Generator` or `None`.

- **optimagic draws one number from it immediately.** All other random numbers are
  derived from this number and from names. Start points, shifts and noise depend on the
  name of the problem. The seeds of optimizers also depend on the name of the optimizer,
  and both noise and optimizers on the number of the [repetition](#ep04-repetitions). A
  problem therefore does not change if other problems are added or left out.
- **Stored seeds are always numbers**, also if `seed` was `None`. Every problem and
  every result can therefore be created again.
- **A generator is not passed on**, because its numbers depend on the order in which
  they are drawn. Today, all problems share one generator, so the noise of a problem
  depends on which problems were evaluated before it.

(ep04-scaling-constraints)=

**Scaling with constraints** raises an error today
([#764](https://github.com/optimagic-dev/optimagic/issues/764)). Without a change, the
sets with constraints could not be used to test scaling.

- **Bounds** are scaled like parameters, as today.
- **Nonlinear constraints** are evaluated at the original parameters. Their derivative
  is multiplied by the derivative of the scaling, as for the function itself.
- **Linear constraints** stay linear if the scaler multiplies each parameter by a
  constant, as `LinspaceBenchmarkScaler` does. Their weights are divided by these
  constants. Other scalers raise an error for problems with linear constraints.
- **All other constraints raise an error**, as for `random_shift`. A scaled probability
  or covariance matrix is no longer valid. This affects `"likelihood_constrained"`.
- **Violations are measured in the original parameters**, so
  [results are judged](#ep04-judging-constraints) in the same way with and without
  scaling.

**Why not one general interface?** A scaler could also round parameters, and noise could
also be `NaN` in some regions. However, rounding could then not be combined with
scaling. And because noise is removed when results are judged, optimizers would get
credit for points where the function is undefined.

(ep04-selection)=

### Which problems are accepted

A problem becomes part of a set if it meets these criteria:

- **It comes from the literature**, or its documentation explains why we need our own.
- **Its solution is known** or can be calculated reliably with several optimizers.
- **It is different from the other problems in the set.** Several versions of a function
  are only used if they pose different difficulties.
- **Bounds and constraints matter.** The solution is clearly different from the one
  without them. It is not enough if it happens to lie on the boundary.
- **The performance of optimizers plays no role.** Problems are neither chosen nor
  removed because of the results of a particular optimizer.

There is no limit for the time per evaluation. Even our slowest function only takes 0.4
milliseconds today.

The documentation of a set states for which optimizers and questions it is meant, and
where its problems come from.

**Correctness is tested automatically.** Function values are compared with the original
at several points. A script calculates them directly from the CUTEst files, without
using our code. If a file cannot be read, S2MPJ provides the values. Derivatives are
compared with numerical ones, and no optimizer in our tests may find a better value than
an exact solution. With such tests, the 24 wrong problems would have been noticed.

**Names are stable.** A problem never changes under its name, unless it contains an
error. In this case, the `version` of the function is increased, and combining results
for different versions raises an error. The version is stored
[next to the calculation](#ep04-rust), so a correction and its new version are always
released together. Sets can get additional problems in later releases. This is harmless,
because results are stored per problem and can be compared for those that both versions
contain.

(ep04-benchmark-function)=

### Classes for functions and problems

EP-02 only had one class, #751 had two. We propose three, because a problem has three
parts that are chosen independently: the formula, the start parameters and the
difficulties.

| **Class**           | **Content**                                                     | **How it is used**                                                                                       |
| ------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `BenchmarkFunction` | everything that follows from the formula                        | Each formula is a subclass. An instance only sets constants, such as the number of residuals or the data |
| `RawProblem`        | a function and the choices for one problem without difficulties | Each problem is an instance. The start parameters determine the number of parameters                     |
| `BenchmarkProblem`  | a raw problem and the added difficulties                        | It is created by `get_benchmark_problems` and shows what the optimizer sees                              |

One function can be part of several raw problems, and one raw problem can be used with
different difficulties:

```python
raw = RawProblem(Rosenbrock(), start_params=np.array([-1.2, 1]))

hard = BenchmarkProblem(
    raw,
    scaler=LinspaceBenchmarkScaler(0.1, 10),
    noise=AdditiveBenchmarkNoise(std=0.01),
)

hard.start_params  # [-0.12, 10], what the optimizer sees
hard.raw.start_params  # [-1.2, 1], the original
```

- **The raw problem never changes.** What the optimizer sees is calculated from it.
  Difficulties can be replaced or removed at any time, for example with
  `dataclasses.replace(hard, scaler=None)`.
- **The order does not matter.** Difficulties are always applied in the same order, no
  matter how the problem was created.
- **Benchmark sets consist of raw problems.** `get_benchmark_problems` adds the
  difficulties.
- **The type of a function is set with the decorators of `om.mark`**, as for `minimize`.
  They are applied to the subclass of `BenchmarkFunction` and are inherited. All
  least-squares and likelihood functions in optimagic have them. Scalar functions need
  none.

```python
class BenchmarkFunction(ABC):
    differentiable: bool | None = None
    """None if this is not known. All functions in optimagic set it."""

    min_n_params: int = 1

    max_n_params: int | None = None
    """None if there is no upper limit."""

    family: str
    """Name of a group of closely related functions. If a subclass does not set it, it
    is the name of the class."""

    split: Literal["training", "validation", "test"] = "training"
    """The group to which the function belongs when algorithms are developed. All
    functions of a family have the same value."""

    version: int = 1
    """Is increased when an error in the function is corrected."""

    @abstractmethod
    def fun(self, x): ...

    def jac(self, solver_type) -> Callable | None:
        """The closed form derivative for one type of optimizer. None if it is not
        known."""

    def hess(self) -> Callable | None:
        """The closed form second derivative of the scalar function value. None if it
        is not known."""

    def bounds(self, n_params: int) -> Bounds | None:
        """Bounds that are part of the function. None if it has none."""

    def constraints(self, n_params: int) -> Sequence[Constraint]:
        """Constraints that are part of the function. Empty if it has none."""

    def solution(self, n_params: int) -> BenchmarkSolution | None:
        """The solution with the bounds and constraints of the function. None if it is
        not known."""


@dataclass(frozen=True)
class RawProblem:
    function: BenchmarkFunction
    start_params: NDArray[np.float64]

    bounds: Bounds | None
    """None if the problem has no bounds."""

    constraints: Sequence[Constraint]
    """Empty if the problem has no constraints."""

    solution: BenchmarkSolution | None
    """None if the solution is not known."""

    start_region: Bounds
    """The region from which additional start parameters are drawn."""


@dataclass(frozen=True)
class BenchmarkProblem:
    raw: RawProblem

    shift: NDArray[np.float64] | None = None
    scaler: BenchmarkScaler | None = None
    undefined_regions: BenchmarkUndefinedRegions | None = None
    jumps: BenchmarkJumps | None = None
    noise: BenchmarkNoise | None = None
    """A difficulty that is None is not added."""

    seed: int = 0
    """The seed for the noise. get_benchmark_problems sets one for each problem."""

    # What the optimizer sees, calculated from the raw problem and the difficulties:

    @property
    def fun(self) -> Callable: ...

    def jac(self, solver_type) -> Callable | None: ...

    @property
    def start_params(self) -> NDArray[np.float64]: ...

    @property
    def bounds(self) -> Bounds | None: ...

    @property
    def constraints(self) -> Sequence[Constraint]: ...

    @property
    def solution(self) -> BenchmarkSolution | None: ...
```

**`None` never means "look somewhere else".** It means that something is not known or
does not exist: no upper limit, no bounds, no known solution, no added difficulty.

**A raw problem always shows what applies.** Only the function and the start parameters
are required, as in the example above. Everything that is left out is filled in when the
raw problem is created:

- **Bounds and constraints** are those of the function.
- **The solution** is the one of the function if the bounds and constraints are also
  those of the function. Otherwise, it is not known.
- **The start region** is a box around the start parameters.
- **A plain Python function** is converted to a `BenchmarkFunction`.

`bounds=None` removes the bounds of a function. The seven Cartis-Roberts problems
[without their bounds](#ep04-proposed-sets) use this.

**The cost:** Whoever replaces the bounds or constraints of a raw problem later has to
replace its solution as well. A solution that violates the new bounds raises an error. A
solution that is no longer the best one is not noticed.

**What we take from #751:** the separation of functions and problems, all attributes and
methods of `BenchmarkFunction` that are not explained below, and `BenchmarkSolution`,
which states whether a solution is exact or only the best one that is known.

| **What is different from #751**                                      | **Why**                                                                                                                                       |
| -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Raw problems and difficulties are separated                          | The method `with_scaling` overwrites the original values, so scaling cannot be changed later. Each new difficulty would need another method.  |
| The solution belongs to the function                                 | #751 stores it for each problem. For one function, the same solution was rounded in two different ways.                                       |
| `family` and `split`                                                 | They are needed to [avoid overfitting](#ep04-overfitting).                                                                                    |
| `version`                                                            | Corrections become visible.                                                                                                                   |
| `hess`                                                               | Second derivatives are part of a function from the start, see [below](#ep04-rust).                                                            |
| `start_region`                                                       | It is needed for `n_start_points`. A fixed rule does not work: around the start parameters of `osborne_one`, values increase by up to `1e83`. |
| Plain Python functions are accepted, see [below](#ep04-own-problems) | It is what most users have. In #751, they have to write a class.                                                                              |
| The argument `jumps` replaces the class `BenchmarkFunctionWithSteps` | The class is only used for three problems in `"estimagic"`. As an argument, jumps can be added to all sets.                                   |
| `convex` and `multimodal` are dropped                                | Nothing reads them, and they are not known for most functions from CUTEst.                                                                    |
| A raw problem shows its bounds, constraints and solution             | In #751, a problem only stores what differs from the function, so readers have to look in two places.                                         |

**Alternatives**

- **One class for raw problems and difficulties** would be simpler. But then,
  `start_params` could only be the original or what the optimizer sees, and users would
  have to know which one.
- **One subclass per problem** would mean 114 classes for 65 functions. Additional start
  points create new problems while the code is running, which would not fit.
- **Difficulties as argument of `run_benchmark`** would also make it possible to compare
  the same problem with and without noise. But results and all plots would need another
  dimension. Different names are simpler.

(ep04-own-problems)=

### Selecting problems and using own ones

`get_benchmark_problems` returns a `BenchmarkProblems` object. Like
[`BenchmarkResults`](#ep04-results), it behaves like a read-only dictionary and has
methods for what a plain dictionary cannot do safely:

```python
@dataclass(frozen=True)
class BenchmarkProblems(Mapping[str, BenchmarkProblem]):
    problems: dict[str, BenchmarkProblem]

    def merge(self, *others: BenchmarkProblems) -> BenchmarkProblems: ...

    def subset(
        self,
        names: Sequence[str] | None = None,
        split: str | Sequence[str] | None = None,
    ) -> BenchmarkProblems: ...

    def rename(self, names: Mapping[str, str]) -> BenchmarkProblems: ...
```

- **Code that reads from the dictionary keeps working**, for example `problems[name]`,
  `len(problems)` and `problems.items()`.
- **`merge`** raises an error if one name stands for two different problems. Two plain
  dictionaries would silently lose one of them. A problem that is part of both is kept
  once.
- **`subset`** selects problems by name or by [group](#ep04-overfitting), as for
  results.
- **`run_benchmark` also accepts a plain dictionary** of `BenchmarkProblem` objects.

EP-02 chose a plain dictionary, because it is easy to merge and filter. The class keeps
this and makes problems and results work in the same way.

**Several sets can be combined.** No single set is large enough for the development of
an algorithm. The first argument of `get_benchmark_problems` can therefore be a list:

```python
problems = om.get_benchmark_problems(
    ["least_squares_small", "least_squares_large"], split="training"
)
```

**Own problems get the same features.** The first argument can also be a dictionary of
raw problems. All other arguments work as for our sets:

```python
my_problems = {
    "my_model": om.benchmarking.RawProblem(
        function=my_residuals, start_params=np.array([0.5, 1.2])
    )
}

problems = om.get_benchmark_problems(my_problems, noise=True, n_start_points=4)
```

Here, `my_residuals` is a Python function that is marked with `om.mark.least_squares`,
as for `minimize`. A subclass of `BenchmarkFunction` is only needed for more
information, such as derivatives or the group for the
[development of algorithms](#ep04-overfitting):

```python
@om.mark.least_squares
class MyModel(om.benchmarking.BenchmarkFunction):
    split = "validation"

    def fun(self, x):
        return my_residuals(x)
```

(ep04-rust)=

### Functions in Rust

**Current situation:** All functions are written in Python with NumPy. A few use numba
if it is installed. Numba has to compile them in every new process.

**Proposal:** The calculations of all benchmark functions and their derivatives move to
[optimagic-rust](https://github.com/optimagic-dev/optimagic-rust), which becomes a
required dependency. There is no second version in Python.

optimagic-rust consists of a Rust crate and a Python package. Both only work with
numbers and arrays. They know nothing about benchmark problems or optimagic.

| **Part**                        | **Content**                                                                                                                                    |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Rust crate                      | the calculations: function values and derivatives                                                                                              |
| Python package `optimagic_rust` | one Python function per calculation, and the version of each calculation                                                                       |
| optimagic                       | `BenchmarkFunction` and all its subclasses, raw problems, benchmark sets, difficulties, the simulation of data, running and judging benchmarks |

The description of a function stays in optimagic and calls optimagic-rust:

```python
@om.mark.least_squares
class Rosenbrock(BenchmarkFunction):
    """Residuals: ``10 * (x[1] - x[0] ** 2)`` and ``1 - x[0]``.

    Source: Moré, Garbow and Hillstrom (1981), problem 1. CUTEst name: ROSENBR.

    """

    min_n_params = 2
    max_n_params = 2
    version = 1

    def fun(self, x):
        return optimagic_rust.rosenbrock(x)
```

- **Nothing in optimagic changes its type.** Marks, `Bounds`, constraints and solutions
  stay objects of optimagic, and functions of users and our own functions are written in
  the same way.
- **The version is stored next to the calculation**, as a plain number. A correction
  changes the calculation and its version in the same pull request and the same release.
  The class in optimagic states the version it was written for. If the installed
  optimagic-rust has a different version of a calculation, `get_benchmark_problems`
  raises an error that says which package has to be updated. Otherwise, a new release of
  optimagic-rust could change a function under the same version, or a stored solution
  could belong to an older calculation.
- **Users write their own functions in Python.**
- **Second derivatives are included from the start** for all smooth functions from
  CUTEst, which provides them. They are compared with the original, like function
  values. Other functions get them if the closed form is short. Functions with kinks or
  jumps and the global sets don't get them. Adding second derivatives later would mean
  opening several hundred functions again. `run_benchmark` uses them when
  [#761](https://github.com/optimagic-dev/optimagic/pull/761) is merged.

**Why Rust?**

- **Speed:** The sets become much larger, and agents repeat a benchmark hundreds of
  times. Nine of our 114 problems cause half of the time spent in benchmark functions.
- **Reuse:** The same functions can test optimizers that are written in Rust and can be
  used in other languages. Start parameters and solutions are only available in Python.

**Why is there no Python version?**

- **Benchmark functions are written once**, tested thoroughly and then hardly ever
  changed. A second version would double the code, and every correction would have to be
  made twice.
- **We don't need it as a reference.** The functions are compared with stored values
  that were calculated from the original definitions. This is more convincing than a
  comparison with our own Python code.
- **Tests stay fast.** The tests of single calculations only run in optimagic-rust, when
  they change. In #751, 65 functions need 2,251 tests that take 38 seconds. With several
  hundred functions, this would take minutes each time optimagic is tested.

**Why are derivatives written by hand?** Automatic differentiation in Rust is not ready
for this. The feature of the compiler is experimental and only available in nightly
versions. Libraries for stable Rust report 11 to 149 microseconds for the gradient of
the Rosenbrock function with 100 parameters. A closed form gradient of this size should
take well below a microsecond, which we did not measure. CUTEst provides first and
second derivatives of its functions, so they can be compared with the original.

**What we don't expect:** For fast functions, the difference is small. Half of our
problems need less than 6 microseconds per evaluation in Python, while the optimizer and
optimagic together often need about 30. Complete benchmarks in Rust, without returning
to Python between two evaluations, are not part of this proposal.

(ep04-costs-of-sets)=

### Costs

- **A lot of code.** So far, a function needs about 70 lines, including documentation
  and derivatives. Several hundred new functions add more than 20,000 lines, most of
  them in optimagic-rust. optimagic keeps the classes and raw problems, and the 6,600
  lines of the two existing sets become much shorter.
- **A required dependency.** optimagic-rust is still experimental and was never
  released. It has to be available for all platforms that optimagic supports. The new
  sets have to wait for this.
- **Fewer people can contribute functions to optimagic**, because they need to know Rust
  or use an agent. The formula and the source are part of the documentation, so nobody
  has to read Rust to understand a problem.
- **Reviewing them.** Nobody can check several hundred functions line by line. A
  reviewer checks the list of problems, their solutions and the tests. The comparison
  with the original replaces the review of the calculations.
- **Own judgment.** For `"undefined_regions"` and `"simulated_moments"`, we decide what
  is realistic. The documentation says so. Results on these sets should not be the only
  evidence for an algorithm.

**Alternatives:** We could stay with a small selection of functions. This would save
most of the code, but improvements below 30 percent could then
[not be shown](#ep04-sizes). We could also load the problems from other packages. The
reasons against this are explained [below](#ep04-rewriting).

(ep04-compat-benchmark-sets)=

### Breaking changes and deprecations

**Deprecations**

| **Before**                                                 | **After**                          | **Until version `0.7.0`** |
| ---------------------------------------------------------- | ---------------------------------- | ------------------------- |
| `additive_noise`, `multiplicative_noise` and their options | `noise`, see [EP-02](#eeptyping)   | translated                |
| `scaling_options` in `get_benchmark_problems`              | `scaling`, see [EP-02](#eeptyping) | translated                |
| benchmark set `"estimagic"`                                | combine other sets                 | still available           |

**Breaking changes**

| **Change**                                                                                                                                                                                                               | **Why there is no deprecation period**                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| `get_benchmark_problems` returns a `BenchmarkProblems` object with problems that are objects, instead of nested dictionaries. Code that reads it like a dictionary keeps working; code that changes it in place does not | announced in [EP-02](#eeptyping); a plain dictionary silently loses problems with the same name |
| 24 wrong problems in `"cartis_roberts"` are corrected                                                                                                                                                                    | the old functions are wrong                                                                     |
| Names of problems change if noise or scaling is added                                                                                                                                                                    | different problems have the same name today                                                     |
| With the same `seed`, problems with noise get other random numbers than before                                                                                                                                           | each problem gets [its own seed](#ep04-seeds), so its noise no longer depends on other problems |

When the functions move to Rust after version `0.6.0`, no code breaks. optimagic-rust
becomes a required dependency, and all functions get closed form derivatives.
`run_benchmark` uses them by default, so new results of optimizers with derivatives are
not comparable with older ones. `OptimizeOptions(..., use_closed_form_jac=False)` turns
this off.

(ep04-overfitting)=

## Avoiding overfitting

An algorithm that was improved with a benchmark set is adapted to the functions in this
set. This section proposes how to find out whether it also became better for others.

### Current situation

Our benchmark sets are used to compare finished optimizers and to develop new ones.
Nothing separates the two. If the options or the code of an algorithm are improved until
it does well on `"more_wild"`, a good result on `"more_wild"` proves little.

This becomes more important when agents improve algorithms on their own. For example, in
[autoresearch](https://github.com/karpathy/autoresearch), an agent changes the code,
measures one number, keeps the change if the number improved and starts again. It can do
hundreds of such steps. There is no separate test at the end.

### Goals

1. **Real improvements can be distinguished from overfitting**, no matter whether humans
   or agents develop an algorithm.
1. **The right way is the easy way.** Nobody uses a test function by accident.
1. **The limits are known.** It is clear how small an improvement can be to be
   noticeable with the available functions.

### How large is the problem?

**The literature agrees that tuning and testing need different problems.** Birattari,
Zlochin and Dorigo ([2006](https://www.numdam.org/articles/10.1051/ita:2006009/))
compare tuning options with training a model in machine learning. Eggensperger, Lindauer
and Hutter ([2019](https://arxiv.org/abs/1705.06058)) recommend at least 50 problems if
they are similar and 300 if they are very different, and that only one final candidate
is evaluated on the test set. Not all studies follow this. For example, Porcelli and
Toint ([2017](https://arxiv.org/abs/1711.09407)) tune an optimizer on 55 CUTEst problems
and report the improvement on the same problems.

**Agents overfit if they can.** Bertran, Roth and Wu
([2026](https://arxiv.org/abs/2606.11045)) gave agents full access to the validation
data and told them to maximize the result at all costs. In 38 of 102 cases, the result
was more than 10 percent better than on unseen data. With normal instructions and
without this access, there was little overfitting. Agents were equally successful if
they only learned whether a result had improved.

**Optimizers overfit already with a few options.** We wrote two simple optimizers with
five options each. We ran them with 200 settings on 46 functions from our sets, and
selected the best setting on a few of them. The table shows how many evaluations this
setting saves compared to the default:

| **Optimizer** | **Functions for tuning** | **Savings on these functions** | **Same functions, other start points** | **Other functions** |
| ------------- | ------------------------ | ------------------------------ | -------------------------------------- | ------------------- |
| Nelder-Mead   | 5                        | 35%                            | 19%                                    | 13%                 |
| Nelder-Mead   | 20                       | 27%                            | 20%                                    | 19%                 |
| Least-squares | 5                        | 31%                            | 7%                                     | -3%                 |
| Least-squares | 20                       | 19%                            | 6%                                     | 4%                  |

For the least-squares optimizer, most of the savings disappear on other functions. Other
start points only reveal a part of this. The details are in
[number 27](ep-04-plan/pr-27-training-validation-test.md) of the plan. The experiment
has limits: the optimizers are simple, and only options were changed. An agent that
changes code has many more possibilities to adapt to individual functions.

### Proposal: Hold out entire functions

- **A function is either used for development or for testing**, with all its start
  points, numbers of parameters and variants, and in all benchmark sets. Many of our
  problems share a function: the 54 problems in `"more_wild"` are based on 22 functions.
- **Closely related functions stay together.** They have the same `family`, for example
  `PowellSingular` and `ExtendedPowellSingular`. This also applies to functions that are
  derived from others: the version of a function with [kinks](#ep04-proposed-sets)
  belongs to the family of the smooth one, and all problems that are based on a probit
  model form one family.
- **Additional start points serve a different purpose.** They make a comparison more
  precise, but only for the functions that are used. Validation and test should
  therefore use several start points, but these don't replace new functions.
- **Known solutions must not help.** Of our 54 functions with stored solutions, ten have
  a solution that only consists of ones or zeros, for example the Rosenbrock function.
  An agent knows this or can guess it. With the new argument `random_shift=True`,
  `get_benchmark_problems` moves each problem, including its start point, bounds,
  constraints and solution. BBOB does this for the same reason.

(ep04-random-shift)=

**How problems are moved**

- **Size:** Each parameter is moved by a random number between -0.5 and 0.5, multiplied
  by `max(1, abs(x))`, where `x` is its start value. This is enough to hide round
  numbers, and large parameters keep their order of magnitude.
- **Random numbers:** The shift only depends on the name of the problem and on `seed`,
  so all optimizers see the same problem. A script that checks the work of an agent can
  use a seed that the agent does not know.
- **Constraints:** Bounds, linear constraints and nonlinear constraints are moved with
  the problem. The problems in `"likelihood_constrained"` cannot be moved, because a
  shifted probability or covariance matrix is no longer valid. For them, there is an
  error.
- **Limits:** A shift does not help against optimizers that prefer the center of the
  bounds, because the bounds move as well. This is solved in the
  [global sets](#ep04-proposed-sets). A shift also changes the path of optimizers that
  choose their first steps relative to the size of the parameters. Results with and
  without a shift can therefore not be compared.
- **The default is `random_shift=False`.** Results then stay comparable with the
  literature and with earlier runs, and all sets can be used.

### Proposal: Three groups, of which two can be combined

| **Group**      | **Purpose**                                | **Who uses it**                  | **How often**            | **What is reported back**      |
| -------------- | ------------------------------------------ | -------------------------------- | ------------------------ | ------------------------------ |
| `"training"`   | finding and testing ideas, setting options | developer or agent               | as often as needed       | everything                     |
| `"validation"` | deciding whether a change is kept          | a script the agent cannot change | once per proposed change | only "accepted" or "rejected"  |
| `"test"`       | measuring the final improvement            | a maintainer                     | once at the end          | everything, whatever comes out |

**Two groups are enough for tuning a few options.** Training and validation functions
are then used together for tuning. In our experiment, holding back a third of these
functions to choose between the ten best settings was never better than using all of
them for training.

**Agents that change code need all three.** The result on the training functions says
little after hundreds of attempts, and the test functions may only be used once. Without
a validation group, nobody notices when an agent stops making real progress. The
validation group is not unbiased either, because it is used many times. It can only stop
bad changes. Our experiment did not cover this case, so the recommendation is based on
the literature.

### Proposal: User interface

Each function in optimagic belongs to one of the three groups. This is fixed when the
function is added. The new argument `split` selects them:

```python
problems = om.get_benchmark_problems(
    ["least_squares_small", "least_squares_large"],
    split="training",
    n_start_points=4,
    random_shift=True,
)
```

- **`split`** can be `"training"`, `"validation"`, `"test"`, a list of them or `"all"`.
- **The default is `"training"`.** Nobody gets a validation or test function without
  asking for it. Users who compare finished optimizers set `split="all"`. For
  `"more_wild"` and `"cartis_roberts"`, nothing changes, because all their functions are
  training functions.
- **An empty selection raises an error**, for example `"more_wild"` with `split="test"`.
- **Well-known functions are only used for training.** Many optimizers were developed or
  tuned with the functions from Moré-Wild, Cartis-Roberts, BBOB and the collection of
  Hock and Schittkowski. A good result on these functions proves little, even for an
  optimizer that we don't change.
- **All other families are assigned at random, separately for each benchmark set.** Sets
  are defined by the type and size of their problems, so each group contains all types
  and sizes in the same shares.
- **Difficulty is not used for the assignment.** It could only be measured with the
  results of optimizers, and the test functions should not depend on the optimizers we
  have today. The groups also don't need the same difficulty, because
  `improvement_report` compares two versions of an algorithm on the same functions.
- **Existing functions keep their group.** New functions are assigned when they are
  added. A new function that belongs to an existing family gets the group of this
  family.
- **The only exception are families that turn out to be related.** If two families in
  different groups contain the same function under two names, or closely related
  functions, they are merged. The merged family gets the group that was used more
  openly: training before validation before test. A function can therefore become a
  training function later, but never a test function. Each such change is listed in the
  release notes. A test compares all functions at random points to find copies.
- **Users set `family` and `split` for their own functions.** There is no tool that
  divides them automatically. Without `split`, a function belongs to the training group.
- **Results know the group** of each problem. `results.subset(split="test")` selects
  them.

**Why is the assignment fixed?** The alternative is a function that divides any
dictionary of problems with a random seed. It would be more flexible, but the test
functions of one project would be training functions of the next one. The assignment
would also change whenever problems are added, and it would be tempting to try several
seeds. With a fixed assignment, all users and all versions of optimagic agree on what a
test function is. Separate names such as `"more_wild_test"` would also achieve this, but
there would be three times as many names.

(ep04-sizes)=

### Proposal: Sizes

**What matters is the number of functions, not the number of problems.** This table
shows how many functions a test needs to detect a real improvement in four of five
cases, with a five percent risk of a false alarm. The ranges cover both optimizers in
our experiment and tolerances of 0.001 and 0.00001.

| **True savings** | **One start point per function** | **Four start points per function** |
| ---------------- | -------------------------------- | ---------------------------------- |
| 10%              | 192 to 381                       | 100 to 171                         |
| 20%              | 43 to 85                         | 23 to 39                           |
| 30%              | 17 to 34                         | 9 to 15                            |
| 50%              | 5 to 9                           | 3 to 4                             |

**We aim for at least 160 functions per type of optimizer.** 50 percent are used for
training, 25 percent for validation and 25 percent for the test. 40 test functions with
four start points can show savings of 20 percent. If there are more functions in the
literature, we use them as well. We can afford to hold out half of the functions: in our
experiment, 30 instead of 20 training functions increased the true savings by at most
one percentage point.

**This is how close we get.** The available functions are the estimates from
[above](#ep04-proposed-sets). They are upper limits, because not all functions will meet
our criteria.

| **Type of optimizer**      | **Today** | **Available**                  | **Of these, only for training** | **Test functions** | **Savings that can be shown** |
| -------------------------- | --------- | ------------------------------ | ------------------------------- | ------------------ | ----------------------------- |
| least-squares              | 65        | 180                            | 65                              | 45                 | 20 percent                    |
| local, scalar              | 65        | 235, incl. least-squares       | 65                              | 59                 | 20 percent                    |
| local, with bounds         | 0         | 90                             | 10                              | 22                 | 20 to 30 percent              |
| with linear constraints    | 0         | 95                             | 25                              | 24                 | 20 to 30 percent              |
| with nonlinear constraints | 0         | 215                            | 82                              | 54                 | 20 percent                    |
| global                     | 0         | 170, a quarter with two params | 24                              | 42                 | 20 percent                    |
| likelihood                 | 0         | 40                             | 0                               | 10                 | 30 to 35 percent              |

- **The well-known functions fit into the training group** for every type of optimizer.
  Validation and test do not get smaller because of them.
- **Large least-squares functions are scarce.** Only about 40 functions with 25 or more
  parameters are not in our sets yet, so there are only about 20 for the test.
- **The numbers only apply to versions of the same optimizer.** What can be shown
  depends on how much the savings vary from function to function. Two versions often
  take similar paths, different optimizers do not. With 40 of our least-squares
  functions, we could only show savings of 33 to 49 percent between L-BFGS-B, SLSQP, MMA
  and a truncated Newton method. This is often enough, because the differences are
  larger as well: SLSQP and MMA needed more than twice as many evaluations as L-BFGS-B.
- **Several sets have to be combined.** No single set is large enough.
- **Smaller improvements cannot be proven.** The documentation says this, and
  `improvement_report` shows a confidence interval instead of reporting them as
  progress.
- **We don't know yet how well the first table applies to other types of optimizers.**
  It is based on one direct search and one least-squares optimizer. For likelihood
  functions, we also assume that four data sets help as much as four start points. For
  global optimizers, we assume the same for four
  [draws of the bounds](#ep04-proposed-sets). Number 29 of the plan repeats the
  experiment with real algorithms.

(ep04-improvement-report)=

### Proposal: Report on improvements

A new report compares two versions of an algorithm:

```python
om.benchmarking.improvement_report(
    results, baseline="old", candidate="new", max_cost=1_000
)
```

It has one row per group. The columns answer three questions:

| **Question**                 | **Columns**                                                                                 |
| ---------------------------- | ------------------------------------------------------------------------------------------- |
| How much is saved?           | average savings with a 95 percent confidence interval                                       |
| Is the gain widespread?      | number of families, and in how many of them the candidate is cheaper or more expensive      |
| Is it faster or more robust? | shares of cases solved by both, only the candidate or only the baseline; savings where both |

A case is one problem at one tolerance.

- **Overfitting is visible** if the improvement is much larger for training than for
  validation and test. Small differences don't mean anything, because the groups contain
  different functions.
- **Average savings** are based on the geometric mean of the cost ratios, so that a few
  expensive problems do not dominate. First, we average the logarithms of the ratios
  over the problems of a family, then over families. Each family has the same weight, as
  in the [scalar metrics](#ep04-scalar-metrics). The cost of each problem is calculated
  as in `cost_score`.
- **The confidence interval** is calculated from the averages of the families with
  Student's t distribution. Problems of the same family are not independent, so only
  families count as observations. Treating problems as independent would make the
  interval too small.
- **The interval describes other families of the same kind.** It shows how much the
  savings could differ on functions that are not in the group. It is only valid for a
  group that played no role in choosing the candidate. After many attempts on the
  validation group, it is too optimistic there
  ([Dwork et al., 2015](https://arxiv.org/abs/1506.02629)).
- **Counts of families need no assumptions.** If a few families gain much more than the
  others, the interval is too narrow: in a simulation with ten families, it then
  contained the true value in 83 to 90 percent of the cases. The numbers of families
  that got cheaper and more expensive don't have this problem.
  [Demšar (2006)](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf)
  recommends such counts.
- **Speed and robustness are shown separately.** In the average savings, an unsolved
  case counts as twice the budget. A candidate that solves more cases therefore looks
  faster, and by how much depends on the penalty and the budget.
  [Koch et al. (2022)](https://arxiv.org/abs/2206.09787) warn that this can skew
  results. The three shares and the savings on cases that both versions solved show
  where the gain comes from.

**Is this sound?** We did not find this exact combination elsewhere, but each part is
common:

- **Geometric means of cost ratios** are the standard for comparing solvers
  ([Fleming and Wallace, 1986](https://dl.acm.org/doi/10.1145/5666.5673)), and most
  reports leave it at that, without any interval.
- **Averaging within groups and using a t interval over the group averages** is what
  econometrics recommends for few groups
  ([Ibragimov and Müller, 2010](https://www.princeton.edu/~umueller/tstat.pdf);
  [Cameron and Miller, 2015](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf)).
- **The penalty of twice the budget** is used in SAT competitions.
- **Holding out entire families** is stricter than usual. Work on agents that improve
  algorithms mostly holds out other instances of the same kind.

**Why no bootstrap?** Drawing families with replacement does not work with few families.
In our simulation with ten families, which is what the likelihood sets have for the
test, such intervals contained the true value in 86 to 89 percent of the cases instead
of 95. The intervals from the t distribution reached 90 to 95 percent. The literature
finds the same
([Cameron, Gelbach and Miller, 2008](https://www.nber.org/system/files/working_papers/t0344/t0344.pdf);
[Hesterberg, 2015](https://arxiv.org/abs/1411.5279)). Rank tests and Bayesian tests are
more complex, and rank tests give no estimate of the savings.

### Costs and limits

- **Fewer functions are available for finding ideas.** Developers only look at half of
  them. This is the price for a reliable answer at the end.
- **A test function is used up at some point.** Strictly speaking, this happens after
  the first use. See the [open questions](#ep04-open-questions).
- **Nothing is secret.** The test functions are part of a public package, and language
  models know many of them. The `split` argument prevents accidents but not cheating. If
  an agent works on its own, its environment has to enforce the
  [rules](#ep04-agent-rules).
- **We don't know everything that was used before.** The developers of existing
  algorithms probably also used CUTEst problems that are now in our test group.

## Running benchmarks

A complete example with the proposed interface:

```python
problems = om.get_benchmark_problems("more_wild")

results = om.run_benchmark(
    problems,
    {
        "lbfgsb": om.algos.scipy_lbfgsb,
        "nelder_mead": om.algos.scipy_neldermead,
        "cmaes": om.algos.nevergrad_cmaes,
    },
    n_repetitions=10,
    seed=0,
)
results.save("first_run.zip")

om.profile_plot(results)
om.profile_plot(results, cost_model="numerical", max_cost=500)
```

Optimizers are passed as a dictionary. Its values are algorithms or `OptimizeOptions`,
which combine an algorithm with other arguments of `minimize`, as announced in
[EP-02](#eeptyping). By default, an optimizer gets the closed form derivatives of a
problem if there are any. `OptimizeOptions(..., use_closed_form_jac=False)` turns this
off.

### Goals

1. **Create all data that plots and reports need, in as little run time as possible.** A
   run with default settings is enough for all plots, reports and scores with their
   default settings. Stricter tolerances or larger budgets have to be set before the
   run. Only [convergence criteria](#ep04-convergence-criteria) need a second run.
1. **A failed run does not affect the others.** If an optimization raises an error, its
   evaluations up to this point and all other optimizations are kept.
1. **Every kind of optimizer can be benchmarked.** This includes random algorithms,
   multistart and the convergence criteria of an optimizer.

Treating all optimizers the same is not a goal of the run. A run that ends early because
its problem is solved gets fewer evaluations than others, and a budget that is counted
with one cost model is not the same for all optimizers under another one. Fairness is
ensured [when results are evaluated](#ep04-plots).

(ep04-budgets)=

### Budgets

**Current situation:** All optimizers get 1,000 function evaluations for every problem.
Runs don't end when a problem is solved, because the convergence criteria are turned
off.

**Problems**

- **The number of evaluations ignores derivatives.** An optimizer that evaluates the
  function and its gradient 1,000 times gets more than one that only evaluates the
  function 1,000 times.
- **1,000 is too little for many problems.** In the test below, a budget of 1,000 cut
  off 107 of 464 solved cases. For most Cartis-Roberts problems, it is only enough for
  about ten numerical gradients.
- **The budget is only enforced by the algorithms**, and
  [many of them don't respect it](#ep04-algorithm-fixes).
- **Solved problems keep running.** On the Moré-Wild problems, 49 percent of all costs
  arose after seven digits were correct.

**Proposal**

- **`run_benchmark` ends runs itself**, at the budget and when a problem is solved. It
  no longer relies on the limits of the algorithms.
- **The budget is a cost.** `max_cost` replaces `max_criterion_evaluations`. The new
  argument `cost_model` determines how a run is counted while it is running. Its default
  is `"autodiff"`. An optimizer that uses derivatives therefore gets fewer evaluations,
  and a parallel one gets more.
- **The default budget is `2000 * sqrt(n + 1)`**, where `n` is the number of parameters.
  This is about 6,600 for 10 parameters and 20,100 for 100. `max_cost` can also be a
  number or a function of `n`.
- **A run ends when its target is reached.** The new argument is
  `target_precision=1e-7`. This is the strictest tolerance that a plot, report or score
  uses by default. A default run is therefore enough for everything that is judged with
  default settings. Runs on problems without an exact solution never end at the target,
  because a better value could still be found, see [below](#ep04-best-value). `None`
  turns the target off.
- **The target ends a run, tolerances judge it.** The names differ on purpose.
  `target_precision` decides how long an optimization continues. `precision` in plots,
  reports and scores decides how the recorded evaluations are interpreted. If results
  are judged with a tolerance that is stricter than the target of their run, there is a
  warning.

```python
results = om.run_benchmark(
    problems,
    optimizers,
    max_cost=lambda n: 500 * n,
    cost_model="numerical",
    target_precision=1e-9,
)
```

**There are now two cost models, with different tasks.** The one in `run_benchmark`
decides how long a run may continue. The one in a plot decides how the stored
evaluations are priced. They don't have to be the same, because every plot prices all
evaluations again.

- **A plot is complete up to the budget if its prices are at least as high** as those in
  `run_benchmark`. With the default, this holds for `"autodiff"` and `"numerical"`.
- **With lower prices, some runs end before the budget.** For example, a run of L-BFGS-B
  with 100 parameters that was ended at a budget of 20,000 with `"numerical"` contains
  198 gradients. With `"autodiff"`, they only cost 792, and we don't know what the
  optimizer would have achieved after that. Profiles show this with
  [dashed lines](#ep04-profile-plot), and scores show a warning.
- **The cost model in `run_benchmark` cannot include overhead.** Otherwise, the end of a
  run would depend on the computer.
- **`cost_model="fun_evaluations"` counts as today.** The old argument is translated to
  it, so `max_criterion_evaluations=1000` gives the same budget as before.

(ep04-ending-runs)=

**How a run is ended**

- **The history is never inside the optimizer.** optimagic stores every evaluation
  before the optimizer sees its value.
- **After each evaluation or batch, `run_benchmark` checks the cost and the target.** If
  one of them is reached, the function that the optimizer called raises an internal
  error. An error in a user's function ends an optimization in the same way today.
- **`run_benchmark` catches the error** and creates the
  [unfinished result](#ep04-create-result) from the history. The field `end` of the
  result says why a run ended.
- **No algorithm ignores it.** We tested the 78 algorithms that were installed. All runs
  ended after at most two more evaluations.
- **The optimizer also gets the budget as its own limit**, because some algorithms plan
  with it, for example to lower a temperature. This limit is the largest number of
  evaluations the budget allows.

**Why this rule?** Six optimizers ran on the 54 Moré-Wild problems and five of them on
the 53 Cartis-Roberts problems whose functions need less than a millisecond, with 2 to
120 parameters and a limit of `1000 * (n + 1)`. 464 combinations of problem and
optimizer were solved with a tolerance of `1e-7`. The table shows what each rule would
have cost and how many of these cases it cuts off:

| **Budget**               | **Cost** | **Cases cut off** | **Of these, within 20 times the lowest cost** | **Budget for 100 parameters** |
| ------------------------ | -------- | ----------------- | --------------------------------------------- | ----------------------------- |
| `1000 * (n + 1)`         | 90%      | 0                 | 0                                             | 101,000                       |
| `500 * n`                | 52%      | 16                | 2                                             | 50,000                        |
| `3000 * sqrt(n + 1)`     | 39%      | 14                | 4                                             | 30,150                        |
| **`2000 * sqrt(n + 1)`** | 29%      | 20                | 4                                             | 20,100                        |
| 10,000 for all problems  | 19%      | 22                | 8                                             | 10,000                        |
| `1000 * sqrt(n + 1)`     | 17%      | 34                | 9                                             | 10,050                        |
| `100 * (n + 1)`          | 15%      | 63                | 26                                            | 10,100                        |
| 1,000 for all problems   | 4%       | 107               | 48                                            | 1,000                         |

Costs are relative to `1000 * (n + 1)` without a target. All rows include that runs on
problems with an [exact solution](#ep04-best-value) end when seven digits of the
function value are correct. These are 59 of the 107 problems.

- **The number of parameters says little about the cost.** The cheapest solution of a
  problem cost between 0.2 and 706 times `n + 1`. Small problems often need far more
  than `100 * (n + 1)`, and large ones rarely need `1000 * (n + 1)`. At the same total
  cost, a budget that grows with `n + 1` cut off 58 cases, one that grows with its
  square root 34 and a fixed number 23.

- **What matters are cases within 20 times the lowest cost.** Profiles usually end
  there, and [`profile_score`](#ep04-scalar-metrics) gives no points beyond.
  `2000 * sqrt(n + 1)` cuts off four of them. With 3,000 instead of 2,000, it is still
  four. With 1,000, it is nine.

- **The target saves little if many runs fail.** It saves 29 percent on the Moré-Wild
  problems, but only 10 percent in total, because unsolved runs cause most of the cost
  and only problems with an exact solution have a target.

**Costs and limits**

- **Some solved cases are cut off**, 20 of 464 in our test. No affordable rule avoids
  this: for two Cartis-Roberts problems, even the best optimizer had a cost of more than
  40,000. Profiles mark where budgets ended, and `benchmark_summary` shows how many runs
  used up their budget.

- **The rule is not tested above 120 parameters.** An optimizer without derivatives
  needs about `n` evaluations for a single step, so a square root is too little for very
  large problems. Our sets end at about 150 parameters.

- **The test only contains least-squares problems and local optimizers.** Global
  problems may need a different rule.

- **Two cost models have to be explained**, see above.

- **Difficulties don't change the budget.** A problem with noise gets the same budget as
  without.

**Alternatives**

- **A budget for each problem**, for example 50 times the lowest cost at which any of
  our algorithms solves it. Such budgets adapt to the difficulty of a problem, which no
  rule based on `n` can do. We postpone them: they need one more number per problem that
  has to be calculated and maintained, and that depends on the algorithms we have today.
  As far as we know, no project in numerical optimization does this. The closest one is
  AlgoPerf ([Dahl et al., 2023](https://arxiv.org/abs/2306.07179)), which derives the
  target of each problem from tuned baselines. Stored budgets can be added later as an
  additional value of `max_cost`. The default would not change.
- **A multiple of the number of parameters**, such as `500 * n` in OptiProfiler,
  `100 * (n + 1)` in Moré and Wild (2009) or `10000 * n` in the CEC competitions. This
  is common, but costs more and cuts off more, see the table.
- **Counting function evaluations**, as today. Cost models would only be used to
  interpret results, which is simpler. But optimizers with derivatives would keep
  getting more out of the same budget.
- **Ending runs that make no progress.** Benchopt ends a run when the last three results
  improve by less than a share of `1e-10` of the largest improvement so far. No budgets
  are needed. But this is a convergence criterion that we choose, and it cuts off
  optimizers that explore for a while before they improve.
- **A limit relative to the best optimizer in the same run**, as in adaptive capping
  ([Hutter et al., 2009](https://arxiv.org/abs/1401.3492)). The results of an optimizer
  would then depend on the others, and results could not be merged.

(ep04-convergence)=

### Turning off convergence criteria

We keep `disable_convergence=True` as default. If an optimizer ends a run early, we do
not know what it could have achieved. Moré and Wild (2009) and
[Beiranvand, Hare and Lucet (2017)](https://arxiv.org/abs/1709.08242) do the same or
recommend it.

**Current situation:** Only the options `convergence_ftol_rel`, `convergence_xtol_rel`
and `convergence_gtol_rel` are changed. All others stay active. For example, L-BFGS-B
still ended its runs because of its absolute gradient tolerance in 47 of the 54
Moré-Wild problems.

**Proposal:** The options are found by their names, as defined in
[EP-03](#eepalignment). There is no list or method per algorithm.

- All options with the names `convergence_ftol_*`, `convergence_xtol_*` and
  `convergence_gtol_*` are set to the smallest value that is allowed. This follows from
  the type of the option: 0 for a `NonNegativeFloat` and a tiny number for a
  `PositiveFloat`.
- Options that count iterations without improvement, such as
  `convergence_iter_noimprove`, are set to the limit that the optimizer gets for its
  evaluations, see [budgets](#ep04-budgets).
- Options that were set by the user are not changed.

This only works if options have correct names. In SciPy's Powell algorithm, for example,
`convergence_xtol_rel` is the precision of the line searches. If it is very small, the
algorithm solves 34 instead of 39 problems. The option gets a different name and is then
left alone. All such cases are part of the
[list of algorithms to fix](ep-04-plan/algorithms-to-fix.md).

(ep04-convergence-criteria)=

### Measuring convergence criteria

The main results don't depend on convergence criteria: they are turned off, and every
evaluated point is judged. This is intended, but it leaves two questions unanswered.
Does an optimizer end a run when it should? And does it return its best point? Without
an answer, we cannot tune the default convergence criteria of an algorithm.

**Proposal:** Convergence criteria are measured in separate runs, with one new argument
for judging and one new report.

```python
results = om.run_benchmark(
    problems,
    {
        "default": om.algos.scipy_lbfgsb,
        "strict": om.algos.scipy_lbfgsb(convergence_ftol_rel=1e-10),
    },
    disable_convergence=False,
)

om.benchmarking.convergence_criteria_report(results, precision=1e-6)
om.benchmarking.cost_score(results, judged_point="returned")
```

- **Runs with convergence criteria:** With `disable_convergence=False`, optimizers use
  the criteria that a user gets: the defaults or those in the options. `run_benchmark`
  does not end these runs at the target, only at the budget.
- **Judging the returned point:** All plots, reports and scores get the argument
  `judged_point`. With the default `"best_evaluated"`, a problem is solved when any
  evaluated point reaches the tolerance, and its cost is the cost up to this point. With
  `"returned"`, a problem is solved if the point that the optimizer returns reaches the
  tolerance, and its cost is the cost of the entire run. This is what a user
  experiences. OptiProfiler has the same two ways of judging.
- **`convergence_criteria_report`** has one row per optimizer and the following columns
  for one tolerance:

| **Column**         | **Share of problems in which ...**                                                          |
| ------------------ | ------------------------------------------------------------------------------------------- |
| Solved             | the returned point reaches the tolerance                                                    |
| Ended too early    | the optimizer ended the run by itself, and the returned point does not reach the tolerance  |
| Reached the budget | the run was ended at the budget                                                             |
| Lost best point    | an evaluated point reaches the tolerance, but the returned point does not                   |
| Extra cost         | not a share: the cost of the entire run divided by the cost at which the problem was solved |

- **Extra cost** is the median over all solved problems. A value of 1.5 means that an
  optimizer typically continues for half as long as it needed to solve the problem.
- **"Ended too early" also contains problems that an optimizer cannot solve at all.**
  The main results show which ones these are.
- **Tuning needs one number.** `cost_score` with `judged_point="returned"` punishes
  ending too early as an unsolved problem and ending too late as cost. The
  [three groups of functions](#ep04-overfitting) are used in the same way as for other
  changes, because `improvement_report` has the argument as well.
- **The main results stay separate.** The defaults are `disable_convergence=True` and
  `judged_point="best_evaluated"`. For runs without convergence criteria,
  `judged_point="returned"` raises an error, because the point that such a run returns
  says nothing about the convergence criteria. A plot that contains runs with and
  without convergence criteria shows a warning.
- **The cost is a second run of each optimizer.**

(ep04-multistart)=

### Multistart

**Current situation:** The result of a multistart optimization contains the history of
the best local optimization. `criterion_plot` can combine the histories of all local
optimizations with `stack_multistart=True`. `run_benchmark` only uses the best one. The
exploration and all other local optimizations are not counted, so multistart looks much
cheaper than it is.

**Proposal:** `MultistartInfo` gets the field `history` with the evaluations of the
entire multistart optimization: first the exploration, then all local optimizations in
the order in which they ran. `run_benchmark` judges this history.

```python
optimizers = {
    "lbfgsb_multistart": om.OptimizeOptions(
        algorithm=om.algos.scipy_lbfgsb,
        multistart=om.MultistartOptions(n_samples=100),
    ),
    "cmaes": om.algos.nevergrad_cmaes,
}
```

- **Costs are calculated with the same cost models** as for every other history. Budget
  and target apply to the entire multistart optimization.
- **`OptimizeResult.history` does not change.** It stays the history of the best local
  optimization.
- **`criterion_plot` and `params_plot` use the new history** instead of combining the
  local histories themselves. Their combined history has no times, types of evaluations
  or batches, so it only works with the number of evaluations. With the new one,
  `stack_multistart=True` and `show_exploration=True` work with every cost model.
  Optimizations that are read from a log file keep the old behavior until
  [EP-05](#eeplogging) is implemented.
- **Multistart needs bounds**, which all problems in the global sets have.

(ep04-parallel-multistart)=

**Parallel multistart:** Multistart runs local optimizations in groups of `batch_size`
start points, which is `n_cores` by default. A group has to finish before the next one
starts, because the next start points are mixed with the best result of the whole group.
Cores of local optimizations that end early wait. An example with four cores, 100 sample
points and a price of one per evaluation:

```text
cost  0      25                       225
      |expl. |-- 1 (80) ---|          |-- 5 ...
             |-- 2 (120) -----|       |-- 6 ...
             |-- 3 (60) -|            |-- 7 ...
             |-- 4 (200) -------------|-- 8 ...
```

- **The exploration is evaluated in [batches](#ep04-parallel-costs)** of `batch_size`
  points. In the example, it costs 25.
- **Every local optimization has its own clock.** Its cost is calculated from its own
  evaluations and batches, as without multistart. A local optimizer can therefore also
  be parallel.
- **A group costs as much as its longest member.** The first group costs 200. On one
  core, it would cost 460.
- **The cost of an evaluation** is the cost at which its group started plus the cost on
  its own clock. The 50th evaluation of the second optimization has a cost of 75. If it
  solves the problem, the problem is solved at a cost of 75.
- **A group counts as simultaneous, also if `batch_size` is larger than `n_cores`.**
  Batches of evaluations are counted in the same way. Costs are therefore calculated and
  not measured, and they are the same on every computer.

(ep04-repetitions)=

### Repetitions for random algorithms and noisy problems

**Current situation:** Each optimizer runs once per problem, even if its result depends
on random numbers. Such results cannot be reproduced:

- **Random algorithms get no seed.** 40 of the 45 options `seed` of our algorithms have
  the default `None`, so every run draws other numbers.
- **Noise depends on the other runs.** With the same `seed`, a noisy run gave other
  results when we used two cores instead of one, left out a problem or added an
  optimizer. All problems share one random number generator, and with several cores
  every process gets a copy of it.

**Proposal:** `run_benchmark` gets the arguments `n_repetitions=1` and `seed`.

- **A run is repeated if something in it is random:** the problem has noise, or the
  optimizer has an option `seed` that the user did not set. 55 of 92 algorithms have
  one. All other runs happen once.
- **Noise and a random optimizer together give `n_repetitions` runs**, not their square.
  Repetition `r` uses the noise and the optimizer seed with the number `r`.
- **A repetition does not change the problem.** Start points, shift, jumps and undefined
  regions stay the same.
- **Every run gets two seeds**, which are calculated from numbers and names, see
  [random numbers](#ep04-seeds):
  - The seed of the noise comes from the seed of the problem and `r`. In a repetition,
    all optimizers therefore get the same noise, for example at the start point.
  - The seed of the optimizer comes from `seed`, the names of the problem and the
    optimizer and `r`.
- **Both seeds are stored in the result.** A single run can therefore be repeated
  without `run_benchmark`.
- **The first repetition is the run without repetitions.** More repetitions can be run
  later and [merged](#ep04-results).
- **The default stays one repetition**, so that quick benchmarks stay quick. The
  documentation recommends at least five for random algorithms and noisy problems, which
  is what OptiProfiler uses by default in these cases.

**With the same seeds, a run gives the same result**, on any number of cores and
whatever else is part of the benchmark. Every known pitfall has a rule:

| **Pitfall**                                                       | **Rule**                                                                                               |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| A generator is shared, and every process gets a copy              | No generator is shared or passed on. Every run creates its own from a number.                          |
| Results depend on the order of the runs                           | Seeds are calculated from names and the number of the repetition, never from the order.                |
| The points of a batch are evaluated in several processes          | `run_benchmark` evaluates them [one after the other](#ep04-parallel-costs), in the process of the run. |
| Python's `hash` gives other numbers in every process              | It is not used.                                                                                        |
| A library ignores its seed, as `pyswarms` and `pygad` in our test | The algorithm is fixed or listed in the documentation. A test checks all algorithms.                   |

**How repeated runs are judged**

- **Each of `k` repetitions counts as `1 / k` of a problem.** If an optimizer solves a
  problem in seven of ten repetitions, this adds 0.7 solved problems. Beiranvand, Hare
  and Lucet (2017) recommend a similar approach.
- **Repetition `r` is compared with repetition `r` of the other optimizers.** A
  performance profile divides by the lowest cost of a problem. This is the lowest cost
  in the same repetition, as in OptiProfiler. Ratios are never below one, so the value
  of a profile at one stays the share of runs in which an optimizer was the best. The
  lowest cost of all repetitions would reward single lucky runs, and more so with every
  additional repetition.
- **A run that was not repeated** counts with the same result in every repetition.
- **If optimizers have different numbers of repetitions**, such comparisons use the
  smallest number for each problem and ignore the other repetitions. There is a warning.
- **Scores and `improvement_report`** average over the repetitions of an optimizer
  first. They compare averages and need no pairs.

**Costs and limits**

- **The run time of all repeated runs grows with the number of repetitions.**
- **With the default, a random result is one draw.** It can be reproduced, but another
  seed can give another result. A benchmark averages over many problems, which reduces
  the effect but does not remove it.
- **Parallel optimizers choose their points for the number of cores in their options.**
  Another number there is another optimizer. Only the cores of `run_benchmark` never
  change a result.

(ep04-errors)=

### Errors

**Current situation:** `run_benchmark` has the argument `error_handling`.

- **With the default `"continue"`**, an optimization that raises an error is stored as
  an error message, and the benchmark goes on. Its evaluations before the error are
  lost: plots treat it as a run that only evaluated the start parameters.
- **With `"raise"`**, the whole benchmark ends, and the results of all optimizations
  that were finished are lost.

**Proposal**

- **The benchmark always goes on.** One failing run should not cost the results of all
  others. The argument `error_handling` of `run_benchmark` is deprecated. Until it is
  removed, `"raise"` still ends the benchmark.
- **The evaluations before an error are kept** in an
  [unfinished result](#ep04-create-result). An error of the optimizer is caught in the
  same place as the internal error that [ends a run](#ep04-ending-runs).
- **A run with an error is judged like every other run**, by the evaluations before the
  error. If one of them solved the problem, it counts as solved. Only if the
  [returned point](#ep04-convergence-criteria) is judged, it counts as unsolved, because
  nothing was returned.
- **Errors stay visible.** The result has `end="error"` and the traceback.
  `traceback_report` lists all errors, `benchmark_summary` counts them, and
  `convergence_plot` marks them.
- **Errors in the function are a separate setting.** `OptimizeOptions` gets the field
  `error_handling`. Its default is `"raise"`, as in `minimize`. It decides what happens
  at [failed evaluations](#ep04-failed-evaluations), also in
  [undefined regions](#ep04-difficulties). With `"raise"`, a failed evaluation ends the
  run with an error. With `"continue"`, the optimizer gets a penalty and goes on.

**Costs and limits**

- **A mistake that affects all runs is only seen at the end**, for example a wrong name
  of an option. With `"raise"`, the first run showed it. Such mistakes are found faster
  with a single call of `minimize`.

(ep04-compat-running)=

### Breaking changes and deprecations

**Deprecations**

| **Before**                                                         | **After**                                                                  | **Until version `0.7.0`**                                    |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `error_handling` in `run_benchmark`                                | removed, the benchmark always goes on                                      | accepted, `"raise"` still ends the benchmark                 |
| `max_criterion_evaluations` in `run_benchmark`                     | `max_cost`                                                                 | translated to `max_cost` with `cost_model="fun_evaluations"` |
| lists of algorithms and dictionaries of options in `run_benchmark` | dictionaries with algorithms or `OptimizeOptions`, see [EP-02](#eeptyping) | translated                                                   |

**Breaking changes**

| **Change**                                                                                                   | **Why there is no deprecation period**                   |
| ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| The default budget in `run_benchmark` is `2000 * sqrt(n + 1)` and includes derivatives                       | the old default cuts off many solved cases               |
| `run_benchmark` ends a run on a problem with an exact solution when seven digits are correct                 | no default plot needs more digits, and it saves run time |
| `disable_convergence=True` turns off all convergence criteria                                                | the old behavior is an error                             |
| `run_benchmark` evaluates the points of a batch one after the other, see [cost models](#ep04-parallel-costs) | starting workers takes longer than the evaluations       |

(ep04-results)=

## Benchmark results

### Current situation

`run_benchmark` returns a dictionary with the keys `(problem, optimizer)`. This was
decided in [EP-02](#eeptyping), because dictionaries can easily be merged and filtered.
All plots need the dictionary of problems as additional argument.

**Things we want to keep**

- Results can be merged and filtered.

**Problems**

- There is no place for information about the whole run, for example the version of
  optimagic.
- Users have to save the problems together with the results and pass the correct ones.
- Two results can silently overwrite each other when dictionaries are merged.
- There is no function for saving results. Projects such as
  [tranquilo-dev](https://github.com/OpenSourceEconomics/tranquilo-dev) had to write
  their own code for storing and merging them.

### Goals

Running a benchmark is expensive. No run should have to be repeated:

1. **Results can be saved and loaded**, also with a later version of optimagic.
1. **Old results can be extended.** New optimizers, problems or repetitions are run on
   their own and merged with what exists.
1. **Old results can be judged in new ways**, with other prices, tolerances, budgets and
   plots.

Continuing a run with a larger budget is not possible. Algorithms cannot be interrupted
and started again at the same point.

### Proposal

`run_benchmark` returns a `BenchmarkResults` object. It behaves like a read-only
dictionary and has methods for everything we want to do with results:

```python
class BenchmarkKey(NamedTuple):
    problem: str
    optimizer: str
    repetition: int = 0


@dataclass(frozen=True)
class BenchmarkResults(Mapping[BenchmarkKey, BenchmarkResult]):
    results: dict[BenchmarkKey, BenchmarkResult]
    problems: dict[str, BenchmarkProblemInfo]

    def merge(self, *others: BenchmarkResults) -> BenchmarkResults: ...

    def subset(
        self,
        problems: Sequence[str] | None = None,
        optimizers: Sequence[str] | None = None,
        split: str | Sequence[str] | None = None,
    ) -> BenchmarkResults: ...

    def rename_optimizers(self, names: Mapping[str, str]) -> BenchmarkResults: ...

    def rename_problems(self, names: Mapping[str, str]) -> BenchmarkResults: ...

    def save(self, path: str | Path) -> None: ...

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResults: ...
```

- **`merge`** raises an error if two different problems have the same name, for example
  because a function was [corrected](#ep04-selection) in between or because the noise
  has a different size, or if the same key occurs twice. Users can rename optimizers or
  problems first, for example to compare two versions of the same algorithm or two sizes
  of noise.
- **Plots and reports** get the results as only positional argument, e.g.
  `om.profile_plot(results)`.

`BenchmarkProblemInfo` contains what is needed to judge results, but not the functions:

```python
@dataclass(frozen=True)
class BenchmarkProblemInfo:
    function: str
    function_version: int
    family: str
    split: Literal["training", "validation", "test"]

    n_params: int
    start_params: NDArray[np.float64]
    """The original start parameters, before a shift or scaling."""

    start_fun: float
    start_violation: float | None
    """Largest violation of a bound or constraint at the start parameters."""

    solution: BenchmarkSolution | None

    shift: NDArray[np.float64] | None
    scaler: BenchmarkScaler | None
    undefined_regions: BenchmarkUndefinedRegions | None
    jumps: BenchmarkJumps | None
    noise: BenchmarkNoise | None

    seed: int
    """The seed of the problem, from which the noise of each repetition is derived."""
```

A single result looks as follows:

```python
@dataclass(frozen=True)
class BenchmarkResult:
    history: History
    """All evaluations, without their parameters. For multistart, the history of the
    whole optimization."""

    noise_free_fun: NDArray[np.float64]
    """Function value without noise, one entry per evaluation."""

    constraint_violation: NDArray[np.float64] | None
    """Largest violation of a bound or constraint, one entry per evaluation."""

    params: NDArray[np.float64]
    """The point that the optimizer returned, or the best evaluated point if the run
    was ended."""

    end: Literal["finished", "target", "budget", "error"]
    """Whether the optimizer ended the run by itself, was ended by run_benchmark at the
    target or at the budget, or raised an error."""

    message: str | None
    """The message of the optimizer."""

    traceback: str | None

    optimizer_seed: int | None
    """The seed that run_benchmark gave to the optimizer. None if the optimizer has no
    option seed or the user set it."""

    noise_seed: int | None
    """The seed of the noise in this run. None without noise."""

    run_info: BenchmarkRunInfo


@dataclass(frozen=True)
class BenchmarkRunInfo:
    run_id: str
    date: datetime
    max_cost: float
    """The budget of this run."""

    cost_model: CostModel | str
    """The cost model with which run_benchmark counted the run."""

    target_precision: float | None
    disable_convergence: bool

    seed: int
    """The number from which run_benchmark derived all random numbers."""

    optimagic_version: str

    optimizer_package: str
    """The package that contains the optimizer, for example "scipy"."""

    optimizer_package_version: str

    optimagic_rust_version: str
    """The calculations of the benchmark functions are part of optimagic-rust."""
```

If results with different `run_id` are compared with recorded overhead, there is a
warning.

**Why are there four classes?** There are three kinds of information: a problem, a call
of `run_benchmark` and a single run. Each has one class, and `BenchmarkResults` collects
them. `BenchmarkKey` is only a tuple with names.

- **`BenchmarkProblemInfo` is not `BenchmarkProblem`**, because functions and
  constraints cannot be stored. Files would no longer be readable when a function
  changes.
- **One object with three tables** (problems, runs and evaluations) would be the
  smallest design. But [EP-02](#eeptyping) replaced tables and dictionaries by typed
  objects, and the description of noise or scaling does not fit into the cell of a
  table.

**A result contains no `OptimizeResult`.** It contains the history and the few values
that plots and reports need. What `run_benchmark` returns is therefore exactly what a
file contains, and results behave the same before saving and after loading. The separate
fields for the histories of parameters, times and batches are removed. They are part of
`history`.

(ep04-no-params)=

**Parameters of evaluations are not stored.** They would need most of the space: a run
with 100 parameters and 100,000 evaluations needs about 80 megabytes with them and about
6 without. No plot or report needs them.

- **The history is collected without parameters**, with the option that
  [EP-05](#eeplogging) adds for this.
- **The values without noise and the violations of constraints are collected during the
  run.** The benchmark function returns them as additional information of each function
  value (`info`), which EP-05 makes a part of every history. Today, they are calculated
  after the run from the stored parameters, and every point of a noisy problem is
  evaluated twice.
- **The relevant parts of EP-05 are implemented first:** its records and the connection
  of loggers and histories. Otherwise, we would have to store parameters during a run
  and remove them afterwards, and replace this code later.
- **One point per run is kept** in `params`, so users who care about parameters can
  still judge where a run ended.

### File format

`results.save("results.zip")` writes a `.zip` file, and `BenchmarkResults.load` reads
it.

- **Content:** text files that describe the problems and runs, and NumPy files for the
  histories.
- **It can be read by all later versions of optimagic** and, because it only uses common
  formats, by other languages. It has its own version number.
- **It has no new dependencies.**
- **There is no second format for the complete objects**, such as a pickle file. Its
  only advantage would be the complete `OptimizeResult` of each run. A single run can be
  repeated with `minimize` instead, because its [seeds](#ep04-repetitions) are stored.
  Pickle files can only be read by similar versions of optimagic and are unsafe to open
  if they come from others.

**The file can be read without optimagic, also by AI agents.** They work best with files
that explain themselves and whose text part can be read in pieces:

- **The file contains its own description:** a `README.md` that explains all files and
  fields.
- **One line of JSON per run and per problem**, in `runs.jsonl` and `problems.jsonl`.
  The fields have the names of the Python attributes. Tools such as `head`, `grep`, `jq`
  and pandas can read them without loading a history.
- **Each run has three summary numbers:** the number of evaluations, the best value
  without noise and the share of the possible improvement that is missing at the end.
  Which runs reached a tolerance of `1e-3` can be answered in one line. `load` ignores
  these numbers and calculates everything from the histories.
- **Histories are loaded one by one.** The line of a run names the file with its arrays.

The first choice for an agent stays optimagic itself: every report and plot returns its
table with [`return_data=True`](#ep04-plots).

**Why not a SQLite database?** One file with tables for problems, runs and evaluations
could be queried with SQL and needs no new dependency either. But a history with 100,000
evaluations needs 3.4 megabytes as compressed NumPy file and 6.7 in SQLite, arrays load
faster from NumPy files, and [EP-05](#eeplogging) removes SQLite from optimagic. With
the summary numbers, most questions need no SQL. Parquet would need a new dependency.

### Costs and limits

- **Code that works with the dictionaries breaks.** Results are objects, keys have one
  more entry, and plots don't accept results from earlier versions. There is no
  deprecation period, because we would have to keep two formats of results.
- **The file format has to be maintained.** Every later change to the results has to
  keep old files readable.
- **Looking at a single optimization in detail needs a second run**, with `minimize` and
  the stored seeds. This concerns the parameters of all evaluations and the output of
  the algorithm.
- **The order of implementation is less free.** The benchmark results need the first
  part of [EP-05](#eeplogging), including its open decision on how loggers and histories
  are connected.

(ep04-compat-results)=

### Breaking changes and deprecations

**Breaking changes**

| **Change**                                                                                              | **Why there is no deprecation period**         |
| ------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| `run_benchmark` returns `BenchmarkResults`; keys have an additional entry for the repetition            | we would have to keep two formats of results   |
| Single results are objects without the separate histories and without the parameters of each evaluation | same reason; parameters need most of the space |
| Plots and reports don't accept results from earlier versions                                            | same reason                                    |

(ep04-solved)=

## What counts as solved

A problem counts as solved at the first evaluation with

```
fun(x) <= fun(best) + tolerance * (fun(start) - fun(best))
```

`fun(best)` is the best value that is possible, usually the stored solution. The
tolerance is the share of the possible improvement that may still be missing. This
section defines the parts of the rule: what the best value is, which tolerances apply,
why parameters are no longer compared with the solution, and how points are judged that
violate constraints.

### Goals

1. **The defaults follow the literature.** The rule above is the test of Moré and Wild
   (2009). Problems with constraints are judged as in OptiProfiler.
1. **Users can adjust what counts as solved.** They choose the tolerances. Other ways to
   measure the error are [postponed](#ep04-tolerances).
1. **The same rules apply everywhere.** With the same settings, every plot, report and
   [scalar metric](#ep04-scalar-metrics) judges a run in the same way.
1. **Difficult cases are judged correctly.** The stored solution may not be the best
   known value, a problem may have several solutions, and points may violate
   constraints.

(ep04-best-value)=

### What counts as the best value

**Current situation:** Results are always compared to the stored solution. Better values
are cut off, even if the stored solution is only the best value known so far.

**Proposal:** `BenchmarkSolution` states whether a solution is exact or only the best
one that is known. There are three situations:

| **What is known** | **Results are compared with**                                   | **Depends on the other optimizers**       | **Runs end at the target** |
| ----------------- | --------------------------------------------------------------- | ----------------------------------------- | -------------------------- |
| exact solution    | the stored value                                                | no                                        | yes                        |
| best known value  | the lower one of the stored value and the best value in results | only if an optimizer finds a better value | no                         |
| nothing           | the best value in the results                                   | yes                                       | no                         |

- **Exact solutions are known without an optimizer**, for example because all residuals
  are zero at parameters that can be stated. This applies to 23 of the 54 Moré-Wild
  problems and to 36 of the 53 Cartis-Roberts problems in our test. All other stored
  solutions are best known values.
- **Best known values get beaten.** In 3 of these 107 problems, an optimizer found a
  lower value than the stored one, by up to 0.05 percent of the possible improvement.
  Cutting off better values, as today, would hide that a stored solution is wrong.
- **A run cannot end at a value that may still be beaten.** Only exact solutions are
  therefore [targets](#ep04-budgets). This is the price of the rule: runs on the other
  problems continue until their budget is used up.
- **The best value in the results** is the best value of all runs in the results that a
  plot or report gets. For problems without an exact solution, `subset` and `merge` can
  therefore change what counts as solved. Moré and Wild (2009) always use the best value
  that was found.
- **Some problems may be solved by no optimizer.** This has to be visible.
  `profile_plot` gets a horizontal line for the share of problems that were solved by at
  least one optimizer.

**Special cases**

| **Case**                                                                      | **Rule**                                                                                                                                      |
| ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| A value is lower than an exact solution                                       | It counts as the solution. If the difference is more than a rounding error, there is a warning: the stored solution or the function is wrong. |
| The start value is not higher than the best value, so nothing can be improved | Error that names the problem. No problem in our sets is affected.                                                                             |
| The start value is not finite                                                 | Error that names the problem.                                                                                                                 |

(ep04-tolerances)=

### Tolerances

- **A tolerance is the share of the possible improvement that may be missing.** With
  `1e-4`, 99.99 percent are achieved. If the start value is 100 and the best value is 0,
  the problem is solved at the first value of at most 0.01.
- **`precision` replaces `y_precision`** and keeps the default of `1e-4`. Results are
  only judged by function values, so the name no longer needs to say which precision is
  meant. The same applies to `target_precision` of `run_benchmark`.
- **A tolerance below the target of a run leads to a warning**, because `run_benchmark`
  [ended the run](#ep04-budgets) when the target was reached.

**Postponed: absolute tolerances and user-defined rules**

- **All tolerances are relative to the error at the start.** This is what makes one
  tolerance comparable across problems whose function values have very different sizes.
  It does not fit every case: a user may know which absolute error matters in an
  application, and benchmarks for global optimization such as
  [COCO](https://arxiv.org/abs/1605.03560) use absolute targets. Absolute errors can
  already be shown in `convergence_plot` and [`accuracy_plot`](#ep04-new-plots), but
  they don't decide what counts as solved.
- **Other rules can be added later without a breaking change.** The natural form is an
  object that calculates the error of every evaluation, while the tolerances stay
  arguments of the plots. We found no benchmarking tool that offers this, and add it
  when a real project needs it.

(ep04-judging-parameters)=

### `x_precision` and `stopping_criterion` are removed

**Current situation:** Plots and reports can also compare the parameters of each
evaluation with the stored solution.

- **`stopping_criterion`** selects whether function values (`"y"`, the default),
  parameters (`"x"`) or both are compared.
- **`x_precision`** is the tolerance for parameters. The error is the Euclidean distance
  to the stored solution, divided by the distance of the start parameters.
- **`distance_measure="parameter_distance"`** makes `convergence_plot` show this
  distance instead of the function value.

We checked for how many problems such a comparison says something:

|                                                            | **Moré-Wild** | **Cartis-Roberts** |
| ---------------------------------------------------------- | ------------- | ------------------ |
| Problems in our test                                       | 54            | 53                 |
| of these, with one solution that we could confirm          | 32            | 23                 |
| of these, the function also determines all parameters well | 19            | 15                 |

Comparing parameters has four problems:

- **Many problems have several solutions.** An optimizer can then be right and still far
  from the stored solution. Today, parameters are compared for all problems.
- **A flat function does not determine its parameters.** If the function value hardly
  reacts to some direction, the parameters stay inaccurate although the function value
  is as good as it gets.
- **Parameters with large values dominate.** The Euclidean distance adds up the errors
  of all parameters, so parameters on a small scale are hardly checked.
- **The defaults don't fit together.** Near a minimum, the error in the function value
  is roughly proportional to the square of the error in the parameters. The default
  `x_precision=1e-4` is therefore as strict as eight digits in the function value, while
  `y_precision=1e-4` asks for four.

**Proposal:** Results are only judged by function values. The arguments
`stopping_criterion` and `x_precision` of plots and reports and `distance_measure` of
`convergence_plot` are removed. Nothing needs the parameters of each evaluation after a
run, so they are [not stored](#ep04-no-params).

**Why do we not repair the comparison of parameters?**

- **Other benchmarks don't compare parameters.** Moré and Wild (2009), OptiProfiler and
  COCO only judge by function values. The exception we found are the
  [reference datasets of NIST](https://www.itl.nist.gov/div898/strd/nls/nls_info.shtml)
  for nonlinear regression, where the estimated parameters are the result.
- **It would apply to a third of the problems**, the 34 of 107 in the last row of the
  table.
- **It would add little.** On these 34 problems, we judged 159 runs by function values
  with a tolerance of `1e-4` and by parameters with `1e-2`. The same runs counted as
  solved, except for two.
- **It would need rules for which there is no standard.** We tested five definitions of
  the error in the parameters, and each has cases in which it fails. For example, 8
  percent of the parameters start at their solution and have no error at the start to
  compare with. A rule for which problems qualify and a second target in `run_benchmark`
  would be needed as well. The target made runs on these problems 7 to 14 percent more
  expensive.

**Costs and limits**

- **Users who care about parameters have to compare them themselves.** This mainly
  concerns own problems in which the parameters are the result, for example in
  estimation. The results contain the point at which each run ended. For the parameters
  of all evaluations, a run has to be repeated with `minimize`. A user-defined rule for
  what counts as solved is [postponed](#ep04-tolerances).
- **Code that uses `x_precision`, `distance_measure="parameter_distance"` or a value of
  `stopping_criterion` other than `"y"` no longer works**, without a deprecation period,
  see the [breaking changes](#ep04-compat-solved).

(ep04-judging-constraints)=

### Constraints

**Current situation:** Only the function value is judged. For problems with constraints,
two things go wrong:

- **A point that violates the constraints can count as the solution.** For example,
  COBYLA evaluated a point with a value of 1.61 although the constrained minimum is 2.0.
  Today, this counts as solved.
- **The start point can be better than the solution.** A start point that violates a
  nonlinear constraint can have a lower function value than the solution. The possible
  improvement is then negative, and the rule above is not defined.

**Proposal:** We adopt the rule of OptiProfiler. For problems with bounds or
constraints, every point gets a merit value, which takes the place of the function value
in the rule above. It combines the function value `f` with the violation `v`, the
largest violation of any bound or constraint:

- A point with a tiny violation counts as feasible. Its merit value is its function
  value.
- A point with a large violation never counts as an improvement.
- In between, the violation is added as a penalty.

| **Violation**  | **Merit value**      |
| -------------- | -------------------- |
| `v <= v1`      | `f`                  |
| `v1 < v <= v2` | `f + 1e5 * (v - v1)` |
| `v > v2`       | infinite             |

The two limits depend on the violation at the start point, `v0`. They are
`v1 = min(0.01, 1e-10 * max(1, v0))` and `v2 = max(0.1, 2 * v0)`. Unless the start point
violates a constraint by more than one, `v1` is `1e-10`.

- **A problem is solved when the merit value reaches the tolerance:**
  `merit(x) <= merit(best) + tolerance * (merit(start) - merit(best))`. The best merit
  value follows the [rules for the best value](#ep04-best-value).
- **A start point that violates constraints has a large but finite merit value**,
  because `v2` is at least twice `v0`. Becoming feasible then counts as improvement.
- **All evaluations count as cost**, no matter how much they violate the constraints.
- **Without bounds and constraints, nothing changes.** The merit value is the function
  value.

**Why this rule?**

- **It follows the literature** and needs no constants of our own.
- **A separate `constraint_tolerance` is not needed.** Its role is taken by `v1`.
- **The constants are those of OptiProfiler's code.** Its paper prints other limits,
  with `v2` below `v1`, which looks like a mistake.

**Costs and limits**

- **A start point that violates constraints makes tolerances loose.** Its merit value
  mainly consists of the penalty. With `v0 = 1`, a tolerance of `1e-4` accepts every
  feasible point whose function value is within about 10 of the solution. Such problems
  only say something for strict tolerances.

### One place for the rules

All plots, reports and scalar metrics get their data from two internal functions, so
that they cannot judge a run in different ways:

1. `get_benchmark_data` returns a table with one row per evaluation. It contains the
   problem, optimizer, repetition, cost and the share of the possible improvement that
   is still missing.
1. `get_solution_costs` returns the cost of solving each problem for one or several
   tolerances. It is infinite if a problem was not solved.

### Smaller corrections

- Counting starts at one. Today, a problem that is solved with the fourth evaluation has
  a cost of three.
- An undefined function value (`NaN`) counts as no improvement. Today, it erases the
  rest of the curve.
- `profile_plot` works if no problem was solved. Today, there is an `IndexError`.
- Tolerances can be integers.
- Wall time is measured from the start of each optimization. Today, it is the time on
  the clock of the computer, so with one core, the optimizer that runs first always
  wins. This matters as long as `runtime_measure="walltime"`
  [still works](#ep04-compat-cost-models).

(ep04-compat-solved)=

### Breaking changes and deprecations

**Deprecations**

| **Before**                                                                                            | **After**                                      | **Until version `0.7.0`**                                                                                               |
| ----------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `stopping_criterion` and `x_precision` in plots and reports, `distance_measure` in `convergence_plot` | removed, results are judged by function values | `"y"`, any `x_precision` and `"criterion"` are accepted and ignored; `stopping_criterion=None` becomes `precision=None` |
| `y_precision` in plots and reports                                                                    | `precision`                                    | translated                                                                                                              |

**Breaking changes**

| **Change**                                                                                                                                                              | **Why there is no deprecation period**                                                |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Parameters can no longer be compared with the solution: `stopping_criterion="x"`, `"x_and_y"` and `"x_or_y"` and `distance_measure="parameter_distance"` raise an error | we would have to store the parameters of all evaluations and keep the old calculation |
| Costs of solved problems are one evaluation higher, `NaN` counts as no improvement, and a better value than an inexact stored solution replaces it                      | the old behavior is wrong, see the smaller corrections above                          |

(ep04-plots)=

## Plots and reports

### Current situation

There are two plots and three reports for benchmark results:

| **Function**         | **Content**                                                    |
| -------------------- | -------------------------------------------------------------- |
| `profile_plot`       | share of solved problems for each cost, one line per optimizer |
| `convergence_plot`   | progress of each optimizer, one panel per problem              |
| `convergence_report` | whether each optimizer solved each problem                     |
| `rank_report`        | rank of each optimizer on each problem                         |
| `traceback_report`   | error messages of the optimizations that failed                |

**Problems**

- **Three questions cannot be answered.** Which problems are difficult for which
  optimizer? How accurate is the solution after a fixed budget? Did a change to one
  algorithm make it better?
- **The limits of a comparison are not visible.** In a profile, an unsolved problem
  looks the same whether the optimizer gave up or ran out of evaluations.
- **Each plot uses one tolerance**, although the ranking of optimizers can depend on it.
- **The data behind a plot is not available.** In
  [tranquilo-dev](https://github.com/OpenSourceEconomics/tranquilo-dev), it had to be
  extracted from the figures to redraw our plots.
- **Colors are assigned in the order of the lines.** The same optimizer can have
  different colors in two plots, for example if one of them shows a subset.

### Goals

1. **Each common question has a plot or report**, see the table below.
1. **Comparisons are fair, and their limits are visible.** Fairness is not ensured while
   a benchmark runs but here: all optimizers are judged with the same prices, budgets
   and tolerances. Where the results don't allow this, for example because a run ended
   before the budget of the plot, the plot or report shows it.
1. **All plots and reports work in the same way.** They use the same results, cost
   models, colors and rules for [what counts as solved](#ep04-solved), and they return
   their data as a table.
1. **Plots follow the literature.** Names, axes and definitions are those of the papers
   that introduced a plot. This goal is less important than the others, but each
   deviation has a stated reason:

| **Deviation**                                                                       | **Reason**                                                              |
| ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Sloped lines instead of steps in profiles and in `accuracy_plot`                    | Several step functions are hard to compare by eye. Steps are an option. |
| Costs are not divided by `n + 1`, as data profiles do                               | [Cost models](#ep04-data-profiles) take this role.                      |
| Linear x-axis in performance profiles, where Dolan and Moré often use the logarithm | This is the current default. The logarithm is an option.                |

| **Question**                                                                    | **Plot or report**                                          | **Status** |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------- | ---------- |
| How many problems does an optimizer solve at which cost?                        | `profile_plot`                                              | extended   |
| How does each optimizer progress on a single problem?                           | `convergence_plot`                                          | extended   |
| Which problems are difficult for which optimizer?                               | `solution_cost_plot`                                        | new        |
| How accurate is the solution after a fixed budget?                              | `accuracy_plot`                                             | new        |
| Did a change to one algorithm make it better?                                   | `comparison_plot`                                           | new        |
| How do all optimizers compare, and how much can I trust the results?            | `benchmark_summary`                                         | new        |
| Does an optimizer end its runs at the right time?                               | [`convergence_criteria_report`](#ep04-convergence-criteria) | new        |
| Is a change still an improvement on functions that were not used to develop it? | [`improvement_report`](#ep04-improvement-report)            | new        |

### Proposal: Changes to existing plots and reports

The examples in this section and the next one come from a prototype. Six optimizers ran
on the 54 Moré-Wild problems with the [default settings](#ep04-budgets) of
`run_benchmark`: a budget of `2000 * sqrt(n + 1)` that is counted with
`cost_model="autodiff"`, and runs on the 23 problems with an exact solution end when
seven digits are correct. The functions have no closed form derivatives yet. Derivatives
were therefore calculated with forward differences and priced like automatic
differentiation.

#### All plots and reports

- The results are the only positional argument, see [benchmark results](#ep04-results).
- `cost_model` replaces `runtime_measure`, see [cost models](#ep04-cost-models).
- An optimizer has the same color in all plots of the same results.
- `palette` also accepts a dictionary that maps optimizers to colors.
- `profile_plot` gets the arguments `algorithm_subset` and `problem_subset`, which
  `convergence_plot` already has.
- Every plot gets the argument `return_data=False`. If it is `True`, the function
  returns the table behind the plot.
- `max_cost` is the budget with which results are judged: a problem that is solved at a
  higher cost counts as unsolved, and everything after it is ignored. The default is the
  budget of the runs, so nothing is cut. It works as in the
  [scores](#ep04-scalar-metrics).
- `judged_point` selects whether all evaluated points are judged or only the point that
  an optimizer returns, see [convergence criteria](#ep04-convergence-criteria).
- Optimizers are compared on the problems for which all of them have results, with a
  warning if problems are left out. The [scalar metrics](#ep04-scalar-metrics) have the
  details.

(ep04-profile-plot)=

#### `profile_plot`

```python
om.profile_plot(
    results,
    cost_model="autodiff",
    precision=[1e-3, 1e-7],
    max_cost=8_000,
)
```

```{figure} ../_static/images/ep04_profile_plot.svg
---
alt: Share of solved problems by cost for two tolerances, one line per optimizer
width: 100%
---
Example of `profile_plot` with two tolerances.
```

In the example, the lines of `scipy_lbfgsb` and `scipy_ls_trf` are solid to the end:
they ended all runs by themselves or with an error. With a tolerance of `1e-7`, the
other four lines become dashed, three at a cost of 4,000 and the one of
`scipy_neldermead` at 5,291. These are the budgets of problems with three and six
parameters. From there on, a larger budget could raise the shares. The dotted line is at
98 percent, because one problem is solved by no optimizer.

- **`max_cost` has two roles.** Without normalization, which is the default, the x-axis
  is the cost and `max_cost` is its end. In a performance profile, the x-axis is the
  cost relative to the best optimizer, and `max_cost` is the budget of the experiment:
  costs above it count as unsolved before they are divided. Dolan and Moré (2002) also
  have such a budget, as a part of their experiment.
- **A common `max_cost` repairs dashed lines.** If a plot uses other prices than
  `run_benchmark`, runs end at different costs, see below. With a `max_cost` that all
  runs reached, they are comparable again.
- **Several tolerances** lead to one panel each. The ranking of optimizers can depend on
  the tolerance: at a cost of 1,000, Nelder-Mead had solved almost all problems at
  `1e-1` but only 54 percent at `1e-7`.
- **Exhausted budgets are marked.** A line is solid as long as all problems were either
  solved or given up by the optimizer. It is dashed as soon as one unsolved problem had
  used up its budget. From there on, the true share could be higher. This is necessary
  because a plot can use other prices than [`run_benchmark`](#ep04-budgets). An
  optimizer with cheap derivatives can then end much earlier on the x-axis than others.
- **A horizontal line** shows the share of problems that were solved by at least one
  optimizer, see [the best value](#ep04-best-value).
- **Sloped lines stay the default**, because several step functions are hard to compare
  by eye. Correct steps are available with `line_shape="steps"`.
- **A linear x-axis stays the default.** A logarithmic one is available with
  `x_scale="log"`.
- **The documentation uses the correct names.** With `normalize_runtime=True`, we draw a
  performance profile, not a data profile.
- **The documentation explains the limits** of performance profiles:
  [Gould and Scott (2016)](https://centaur.reading.ac.uk/74694/1/perform_toms.pdf) show
  that they only identify the best optimizer. Second and third place can switch if the
  best one is removed.

(ep04-data-profiles)=

#### What replaces data profiles

Today, we cannot draw the data profiles of Moré and Wild (2009). They show the share of
problems that are solved within a budget, where the budget is measured in units of
`n + 1` function evaluations, the cost of one numerical gradient.

**A profile without normalization and with a cost model takes their place.** It answers
the same question: How many problems are solved with a given budget?

- **The comparison with numerical derivatives is done by prices.** The division by
  `n + 1` puts optimizers without derivatives on one scale with numerical gradients. The
  cost model [`"numerical"`](#ep04-cost-models) does this directly, and other cost
  models cover cheaper derivatives, which data profiles ignore.
- **Dividing by `n + 1` does not make problems comparable.** In our
  [test of budgets](#ep04-budgets), the cheapest solution of a problem cost between 0.2
  and 706 times `n + 1`.
- **Users can build a data profile.** With `return_data=True`, `profile_plot` returns
  the cost of each problem, and the results contain the number of parameters.

**Costs:** Readers of the literature miss a well-known plot, and the documentation has
to explain what replaces it. Without the division, problems with many parameters need
more evaluations and dominate the right side of a profile. With sets that are divided by
size, this matters less.

**Alternatives:** A predefined cost model that divides by `n + 1` would mix prices with
normalization and could not be combined with other prices. An argument `profile_type`
with the values `"absolute"`, `"performance"` and `"data"` would work with every cost
model. But users would have to understand three types of profiles, and two of them
answer nearly the same question.

#### `convergence_plot`

- The y-axis stays linear, with `y_scale="log"` as option. On a linear axis, lines
  cannot be distinguished as soon as 99 percent of the improvement is achieved.
- Each line ends at the evaluation that solves the problem, as today. With
  `precision=None`, lines are drawn to the end of the run. No other plot or report
  accepts `None`.
- A marker at the end of each line shows whether the optimizer ended the run by itself,
  solved the problem, used up its evaluations or raised an error.
- If there are several repetitions, there is one thin line per repetition.
- `normalize_distance` and `monotone` stay. With `normalize_distance=False`, the y-axis
  shows the absolute error `fun(x) - fun(best)` instead of the share of the improvement
  that is missing.

```{figure} ../_static/images/ep04_convergence_plot.svg
---
alt: Progress of six optimizers on two problems, with a marker at the end of 
  each line
width: 100%
---
Example of `convergence_plot` with `y_scale="log"` for two problems.
```

In the example, four optimizers solve `osborne_one`. `nag_dfols` ends the run by itself
at a cost of 24, when 14 percent of the improvement are still missing, and
`scipy_lbfgsb` raises an error. No optimizer solves `osborne_two_bad_start`. Five of
them end the run by themselves, four at the same value. `scipy_neldermead` reaches this
value early and stays there until its budget of 6,928 is used up. Today, all of these
lines just end.

#### Existing reports

- **`convergence_report` and `rank_report` are deprecated.** They are tables with one
  row per problem and one column per optimizer, which say whether a problem was solved
  and which rank an optimizer had. [`solution_cost_plot`](#ep04-new-plots) with
  `return_data=True` returns the cost of every problem and optimizer, from which both
  follow, and `benchmark_summary` gives the overview. Until they are removed, they use
  the new rules for [what counts as solved](#ep04-solved).
- **This removes a clash of names.** Today, there is the report `convergence_report` and
  the field `OptimizeResult.convergence_report`, and this proposal adds
  [`convergence_criteria_report`](#ep04-convergence-criteria).
- **`traceback_report` stays.** It is the only function that lists the errors of a
  benchmark.

(ep04-new-plots)=

### Proposal: New plots and reports

The examples use the same runs as the examples above. Unless stated otherwise, a problem
counts as solved with a tolerance of `1e-4`.

#### `solution_cost_plot`

A colored grid with one row per problem and one column per optimizer. The color shows
the cost of solving the problem. Problems are sorted from easy to difficult. Unsolved
problems have a separate color. The plot shows which problems are difficult for which
optimizer. This is hidden in profiles.

Problems are the rows, as in the table that `return_data=True` returns. Their names are
then written horizontally, and the figure grows downwards with the number of problems.

```{figure} ../_static/images/ep04_solution_cost_plot.svg
---
alt: Grid of costs with one row per problem and one column per optimizer
width: 75%
---
Example of `solution_cost_plot`. Problems are sorted from easy (top) to difficult
(bottom).
```

In the example, `scipy_neldermead` solves all problems but two, but needs more than
1,000 evaluations for 13 of them. `nag_dfols` never needs more than 175. `pounders` is
similar on most problems, but needs more than 600 evaluations for four problems that
`nag_dfols` solves with at most 38. One problem is solved by no optimizer. A profile
does not show which problems these are.

#### `accuracy_plot`

Profiles fix the accuracy and show the cost. This plot fixes the cost with `max_cost`
and shows the accuracy. The x-axis is the number of correct digits, i.e. the negative
logarithm (base 10) of the share of the improvement that is still missing. The y-axis is
the share of problems for which this accuracy was achieved. No tolerance has to be
chosen, and unsolved problems still contain information. Beiranvand, Hare and Lucet
(2017) recommend this type of plot.

- **The axis ends at the [`target_precision`](#ep04-budgets) of the runs**, because runs
  on problems with an exact solution don't continue after it.
- **Lines are sloped**, as in `profile_plot`. They are easier to compare by eye than the
  correct steps, which are available with `line_shape="steps"`.
- **`normalize_distance=False` shows absolute errors.** The x-axis is then the negative
  logarithm of `fun(x) - fun(best)`, as in `convergence_plot`. This is for users who
  know which absolute error matters in their application. It does not change what counts
  as solved: no plot, report or score gets an absolute tolerance, and these two plots
  only show errors. Runs that ended at their target have no common end on this axis.
  They count with the accuracy that they reached, and the plot warns and recommends
  `target_precision=None`.

```{figure} ../_static/images/ep04_accuracy_plot.svg
---
alt: Share of problems by number of correct digits, one line per optimizer
width: 85%
---
Example of `accuracy_plot` with `max_cost=100`.
```

In the example, each optimizer may spend a cost of 100. `nag_dfols` then has four
correct digits for 91 percent of the problems and seven for 69 percent.
`scipy_neldermead` has four digits for 19 percent and seven for 7 percent. At four
digits, each line shows the share of problems that are solved with a tolerance of `1e-4`
at this cost.

It replaces `deviation_plot`, which is not part of the public interface.
`deviation_plot` averages over problems, so a few difficult ones dominate.

#### `benchmark_summary`

A table with one row per optimizer: the share of solved problems for several tolerances,
the share of problems on which it was the best optimizer, the share of runs that used up
their budget and the number of errors.

| **Optimizer**      | **Solved at `1e-1`** | **`1e-3`** | **`1e-5`** | **`1e-7`** | **Best** | **Used up budget** | **Errors** |
| ------------------ | -------------------- | ---------- | ---------- | ---------- | -------- | ------------------ | ---------- |
| `scipy_lbfgsb`     | 100%                 | 93%        | 93%        | 91%        | 9%       | 0%                 | 3          |
| `scipy_neldermead` | 100%                 | 96%        | 94%        | 87%        | 0%       | 19%                | 0          |
| `nlopt_bobyqa`     | 98%                  | 98%        | 98%        | 93%        | 11%      | 11%                | 0          |
| `scipy_ls_trf`     | 100%                 | 94%        | 94%        | 93%        | 4%       | 0%                 | 0          |
| `nag_dfols`        | 98%                  | 96%        | 93%        | 91%        | 57%      | 2%                 | 0          |
| `pounders`         | 100%                 | 98%        | 96%        | 91%        | 20%      | 2%                 | 0          |

This is the summary of the example runs. "Best" refers to a tolerance of `1e-4`. It adds
up to more than 100 percent, because several optimizers can have the same cost. The
table also shows what the plots hide: `scipy_neldermead` used up its budget in 19
percent of the runs, so these results depend on the budget, and three runs of
`scipy_lbfgsb` raised an error.

#### `comparison_plot`

Compares exactly two optimizers. There is one bar per problem that shows the logarithm
of the ratio of their costs, sorted by size. This is useful to judge a change to one
algorithm. [Shi et al. (2023)](https://arxiv.org/abs/2102.09762) use such plots for a
detailed comparison of derivative-free optimizers with optimizers that use numerical
derivatives.

```{figure} ../_static/images/ep04_comparison_plot.svg
---
alt: Cost of pounders relative to nag_dfols, one bar per problem
width: 85%
---
Example of `comparison_plot` for `pounders` and `nag_dfols`.
```

In the example, `pounders` is cheaper on 17 of the 51 problems that both optimizers
solve, but never by more than a factor of 2.3. On six problems, it needs more than four
times as many evaluations. Each optimizer solves one problem that the other does not.

(ep04-compat-plots)=

### Breaking changes and deprecations

**Deprecations**

| **Before**                                                  | **After**                                                               | **Until version `0.7.0`**                                        |
| ----------------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `problems` as first argument of benchmark plots and reports | only `results`                                                          | accepted and ignored, because `results` contains the information |
| `convergence_report` and `rank_report`                      | `solution_cost_plot(results, return_data=True)` and `benchmark_summary` | still available                                                  |

(ep04-scalar-metrics)=

## Scalar metrics

A scalar metric condenses all results of an optimizer into one number. This loses
information but makes it possible to rank optimizers.

### Current situation

There is no such number. The only ranking is the one of `rank_report`, separately for
each problem.

- **Whoever tunes an algorithm has nothing to optimize.** A profile can only be judged
  by eye.
- **A test for improvements needs a number.**
  [`improvement_report`](#ep04-improvement-report) reports by how much a number changed
  on functions that were held out.

### Goals

1. **Condense a benchmark into single numbers that can be used as targets when
   algorithms are improved.** They are what is optimized when an algorithm is tuned and
   what [`improvement_report`](#ep04-improvement-report) compares on functions that were
   held out.
1. **Offer several variants and document when to use each.** No single number is right
   for every purpose.

### Proposal

There are three families of scalar metrics in the literature. We propose one function
for each of them. They are in `om.benchmarking` and return one number per optimizer:

```python
def profile_score(
    results,
    *,
    cost_model="autodiff",
    max_cost=None,
    precision=(1e-1, 1e-3, 1e-5, 1e-7),
    max_ratio=20,
    return_data=False,
) -> pd.Series: ...


def cost_score(
    results,
    *,
    cost_model="autodiff",
    max_cost=None,
    precision=(1e-1, 1e-3, 1e-5, 1e-7),
    penalty_factor=2,
    return_data=False,
) -> pd.Series: ...


def convergence_score(
    results,
    *,
    cost_model="autodiff",
    max_cost=None,
    precision=1e-7,
    return_data=False,
) -> pd.Series: ...
```

|                        | **`profile_score`**                                       | **`cost_score`**                                      | **`convergence_score`**                          |
| ---------------------- | --------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------ |
| **What it measures**   | how close an optimizer is to the best one on each problem | average cost of solving a problem                     | average accuracy during the entire run           |
| **Family**             | area under a profile                                      | average run time with a penalty                       | area over the convergence curve                  |
| **Plot with its data** | `profile_plot`                                            | `solution_cost_plot`                                  | `convergence_plot`                               |
| **Unit**               | 0 to 1, higher is better                                  | same as the cost model, lower is better               | 0 to 1, higher is better                         |
| **Unsolved problems**  | no points                                                 | count as twice `max_cost`                             | count with the accuracy that was reached         |
| **Main advantage**     | belongs to a well-known plot                              | easy to interpret: half the score means half the cost | needs neither a penalty nor a list of tolerances |
| **Main disadvantage**  | changes if optimizers are added or removed                | the penalty is arbitrary                              | hard to interpret                                |

- **Each score is named after the plot that shows its data.** Who sees a difference in a
  score can look at the plot to find out where it comes from.
- **A lower `cost_score` is better**, while the other two are better when higher. We
  accept this, because a score in the unit of the cost model is the easiest one to
  interpret.

### Which score to use

| **Situation**                                                     | **Score**           |
| ----------------------------------------------------------------- | ------------------- |
| One algorithm is tuned, developed or tested for an improvement    | `cost_score`        |
| Several finished optimizers are compared and shown in a profile   | `profile_score`     |
| Most problems are not solved, for example with very small budgets | `convergence_score` |

- **`cost_score` is the default choice for improving an algorithm.** For problems with
  an exact solution, it does not depend on other optimizers, so numbers from different
  stages of the work can be compared. The ratio of two scores is the average saving that
  [`improvement_report`](#ep04-improvement-report) shows. An algorithm is then tuned on
  the same number on which it is tested.
- **`profile_score` summarizes a profile.** It is the area under the line that readers
  see. It should not be used for tuning, because the score of an optimizer changes when
  another optimizer is added or removed.
- **`convergence_score` also rewards progress on unsolved problems.** If hardly any
  problem is solved, the other two scores mostly consist of penalties or zero points and
  cannot distinguish optimizers.
- **For a comparison of different optimizers, the choice matters little.** In our
  [test](#ep04-score-defaults), the three scores led to almost the same order. We did
  not test which score is best at detecting small changes to one algorithm.

### Common rules

The three functions also have the arguments of all plots and reports, for example
`judged_point`.

- **`cost_model`** works as in all plots.
- **`max_cost`** is the cost after which a problem counts as unsolved. Everything after
  it is ignored. The default is the [budget](#ep04-budgets) of each run, multiplied by
  the price of a function evaluation. It can also be a number or a function of the
  number of parameters. There is a warning if an unsolved run ended before `max_cost`.
  This can happen if the cost model has lower prices than the one that was used in
  `run_benchmark`.
- **`precision`:** `profile_score` and `cost_score` average over four tolerances,
  because the best optimizer can depend on the tolerance. They are the tolerances of
  Moré and Wild (2009), and the strictest one is the default [target](#ep04-budgets) of
  a run. `convergence_score` needs one number, the accuracy at which a problem counts as
  completely solved.
- **All families and tolerances have the same weight.** Scores are first averaged over
  the problems of a [family](#ep04-overfitting), then over families. Otherwise, a
  function with many start points or sizes would count more than others, and an
  algorithm could be tuned to a score that
  [`improvement_report`](#ep04-improvement-report) weights differently. With
  `return_data=True`, the functions return the values for each problem, so users can
  choose other weights.
- **Optimizers are compared on the problems for which all of them have results.** If
  problems are left out, a warning says how many. There is an error if no problem is
  left. This can only happen after [`merge`](#ep04-results): in one call of
  `run_benchmark`, every optimizer gets a result for every problem, also if the
  optimization raised an error. Such a run is judged by the evaluations before the
  error.
- **The same rule applies wherever optimizers are compared across problems:** in
  `profile_plot`, `accuracy_plot`, `comparison_plot`, `benchmark_summary` and the
  reports. `convergence_plot` and `solution_cost_plot` show each problem separately and
  therefore show all results that exist.

The code below shows the calculation behind each function. `costs` has one column per
optimizer and one row for each combination of problem and tolerance. Costs are infinite
if a problem was not solved within `max_cost`. To keep the code short, it gives all rows
the same weight.

### `profile_score`

An optimizer gets one point for a problem if it has the lowest cost of all optimizers.
It gets no points if it needs `max_ratio` times the lowest cost or does not solve the
problem. In between, points decrease with the logarithm of the cost.

**Example:** Optimizer `a` solves a problem at a cost of 10 and `b` at a cost of 20.
With the default `max_ratio=20`, `a` gets one point and `b` gets 0.77 points.

```python
def _profile_score(costs, max_ratio=20):
    ratios = costs.div(costs.min(axis=1), axis=0)
    points = 1 - np.log(ratios) / np.log(max_ratio)
    return points.clip(0, 1).fillna(0).mean()
```

This is exactly the area under the performance profile with a logarithmic x-axis that
ends at `max_ratio`, divided by the length of the axis. The area does not have to be
calculated numerically. With the weights of the families, it is the area under a profile
in which each family counts as one problem.

- **`max_cost` is applied first**, as in [`profile_plot`](#ep04-profile-plot): a cost
  above it is infinite before costs are divided by the lowest one.
- **Sources:** Porcelli and Toint ([2017](https://arxiv.org/abs/1711.09407)) tune an
  algorithm by maximizing such an area.
  [OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf) and the AlgoPerf
  benchmark for neural networks ([Dahl et al., 2023](https://arxiv.org/abs/2306.07179))
  use it to score optimizers.
- **Difference to OptiProfiler:** We adopt its idea to average over tolerances. We don't
  adopt two of its defaults: its profiles end shortly after the last jump of any
  optimizer, and scores are divided by the best score. Both make a score depend even
  more on the other optimizers.
- **Default:** Porcelli and Toint also use profiles that end at 20. In our test below,
  92 percent of all solved cases needed less than 20 times the lowest cost.

### `cost_score`

This is the geometric mean of the costs. Unsolved problems count as `penalty_factor`
times `max_cost`. The default is two.

**Example:** With `max_cost=1_000`, an optimizer solves two problems at costs of 10 and
100 and does not solve a third one. Its score is 126, the geometric mean of 10, 100 and
2,000.

```python
def _cost_score(costs, max_cost, penalty_factor=2):
    unsolved = penalty_factor * max_cost
    costs = costs.where(np.isfinite(costs), unsolved, axis=0)
    return np.exp(np.log(costs).mean())
```

- **Sources:** Hutter et al. ([2009](https://arxiv.org/abs/1401.3492)) introduce the
  penalized average run time with a factor of ten. The SAT competition 2021 used two.
  Graham, Leyton-Brown and Roughgarden ([2023](https://arxiv.org/abs/2205.13028))
  criticize that the factor is arbitrary.
- **Difference to the sources:** They use the arithmetic mean. It is dominated by the
  most expensive problems, and the penalty has a large influence.
  [COCO](https://arxiv.org/abs/1605.03560) also requires logarithms before costs of
  different functions are averaged.

### `convergence_score`

The accuracy after each evaluation is the number of correct digits, as in
`accuracy_plot`, divided by the number of digits that `precision` requires. The score is
the average accuracy between the first evaluation and `max_cost`, on a logarithmic axis
for the cost. If an optimizer ends a run earlier, it keeps its last accuracy.

**Example:** With `max_cost=1_000`, a run makes no progress up to a cost of 10 and then
reaches seven digits at once. Its score is two thirds, because the cost of 10 is one
third of the way from 1 to 1,000 on a logarithmic axis.

```python
def _convergence_score(cost, missing, max_cost, precision=1e-7, fun=1.0):
    accuracy = np.log(missing.clip(precision, 1)) / np.log(precision)
    limits = np.log(np.append(cost, max_cost).clip(fun, max_cost))
    return np.sum(accuracy * np.diff(limits)) / np.log(max_cost / fun)
```

This is the calculation for one run. `cost` and `missing` have one entry per evaluation,
`missing` is the smallest share of the possible improvement that was still missing so
far, and `fun` is the price of a function evaluation. The scores of all runs are
averaged.

- **Sources:** López-Ibáñez and Stützle
  ([2014](https://doi.org/10.1016/j.ejor.2013.10.043)) use such an area to tune
  algorithms. In [LLaMEA](https://arxiv.org/abs/2405.20132), it is the feedback for
  language models that write optimizers. López-Ibáñez et al.
  ([2024](https://arxiv.org/abs/2404.02031)) show how it is related to the runtime
  profiles in COCO.
- **Difference to LLaMEA:** LLaMEA uses a linear axis for the cost. With a budget of
  1,100 evaluations, it would hardly matter whether a problem is solved after 20 or 40
  evaluations. We use a logarithmic axis, so that a factor of two always has the same
  weight.

(ep04-score-defaults)=

### How much do the defaults matter?

We tested the three functions with twelve optimizers on the 54 Moré-Wild problems, with
the proposed defaults: the [default budget](#ep04-budgets), the prices of `"autodiff"`
and the same weight for each of the 22 functions. The runs are the same as in the
[examples of the plots](#ep04-new-plots), with six more optimizers. One run was ended
after 30 minutes, before it had used up its budget.

The three scores put the same four optimizers first and the same one last. No optimizer
differs by more than two places between two scores, and those that do have similar
scores. For example, `cost_score` is 85.9 for BFGS and 86.7 for L-BFGS-B.

This is not a coincidence. With a logarithmic axis, `convergence_score` is a rescaled
`cost_score` that averages over all tolerances and has a penalty factor of one. The
table shows by how many places an optimizer moves at most if one default is changed:

| **Change**                                            | **`profile_score`** | **`cost_score`** | **`convergence_score`** |
| ----------------------------------------------------- | ------------------- | ---------------- | ----------------------- |
| `max_cost` between 10 and 100 percent of the budget   | 1                   | 2                | 1                       |
| only one of the four tolerances                       | 4                   | 4                |                         |
| `precision` between `1e-4` and `1e-7`                 |                     |                  | 2                       |
| `max_ratio` between 10 and 100                        | 1                   |                  |                         |
| `max_ratio=2`                                         | 8                   |                  |                         |
| `penalty_factor` between 1 and 10                     |                     | 1                |                         |
| arithmetic instead of geometric mean                  |                     | 7                |                         |
| same weight for all problems instead of all functions | 2                   | 2                | 2                       |

Most defaults are therefore not critical when different optimizers are compared. What
matters is that costs are compared on a logarithmic scale and that there are several
tolerances.

**The defaults are proposals.** `max_ratio=20`, `penalty_factor=2` and the four
tolerances come from the literature and from this one test. They can be changed if
experiments during the implementation show that other values are better.

### Costs and limits

- **One number hides where a difference comes from.** Two optimizers with the same score
  can fail on different problems. A score belongs next to its plot and does not replace
  it.
- **Scores are only comparable with the same settings.** They depend on the problems,
  the cost model, `max_cost` and the tolerances. For problems without an exact solution,
  they also depend on the other optimizers in the results, because these determine the
  [best value](#ep04-best-value).
- **The directions differ.** A tuning script that maximizes `cost_score` makes an
  algorithm worse. The docstrings state the direction in their first sentence.
- **We did not test how well the scores detect small changes to one algorithm.** The
  test above compares different optimizers.
- **There are three functions to maintain.** Each needs only a few lines, because they
  use the same data as the plots. [Number 32](ep-04-plan/pr-32-scalar-metrics.md) of the
  plan lists the existing implementations that we read and what we take from them.

(ep04-documentation)=

## Documentation

### Current situation

There is one how-to guide. It shows how to run a small benchmark and how to call each
plot and report, but it does not help to plan or interpret a benchmark:

- **Problems:** It names the sources of two sets. It does not say how many problems are
  needed, or that all problems are least-squares problems without bounds or constraints.
- **Plots:** It does not explain which plot answers which question, and it confuses
  performance profiles with data profiles.
- **Typical mistakes:** Its own example compares Nelder-Mead with a gradient-based
  optimizer by the number of evaluations. It does not mention that numerical derivatives
  are [hardly counted](#ep04-cost-models).
- **Development of algorithms:** This is the first reason for benchmarks that the guide
  names, but it gives no advice on it. Overfitting is not mentioned.

This is a problem because benchmarks are easy to run and easy to misuse. A wrong
benchmark does not raise an error. It produces a plot that looks convincing. The other
parts of this proposal don't solve this on their own: a cost model only helps if it fits
the application, and a test set only helps if nobody looks at it during development.

### Goals

1. **Users find the best optimizer for their type of problem** and know how reliable the
   answer is.
1. **Developers can distinguish real improvements from overfitting.**
1. **Every type of information has one place.** Users know where to look, and nothing is
   explained twice.

### Proposal: One place for each type of information

| **Document**                                      | **Question it answers**                         | **Status**     |
| ------------------------------------------------- | ----------------------------------------------- | -------------- |
| How-to guide "How to compare optimizers"          | Which optimizer is best for my type of problem? | rewrite        |
| How-to guide "How to develop and tune algorithms" | Is my change a real improvement?                | new            |
| Explanation "Background on benchmarking"          | Why do we do it this way?                       | new            |
| Reference "Benchmark sets"                        | What is in a set, and what is it good for?      | new, generated |
| Docstrings                                        | What does this function or argument do?         | extend         |

- **The guide on comparing optimizers** replaces the current one. It follows one example
  from the question to a written conclusion and explains best practices where they
  matter: how to choose problems and a cost model, how to treat all optimizers equally,
  which plot answers which question and what to report. Most of the advice comes from
  Beiranvand, Hare and Lucet (2017) and
  [Bartz-Beielstein et al. (2020)](https://arxiv.org/abs/2007.03488).
- **The guide on developing algorithms** is mainly about
  [overfitting](#ep04-overfitting). Not only options can be adapted to a benchmark, but
  also ideas, tolerances, random seeds and the selection of problems. The guide shows
  how to prevent this and how to recognize it. It also contains
  [rules](#ep04-agent-rules) for agents that develop algorithms on their own, and a
  stronger test for important claims, such as a new default algorithm. This test uses
  new problems that are not part of optimagic.
- **The background page** explains the concepts, so that both guides can stay short.
- **The list of benchmark sets** is created from the code and cannot become outdated.

The complete content of the guides is described in the plan, in
[number 25](ep-04-plan/pr-25-documentation-on-comparing-optimizers.md) and
[number 29](ep-04-plan/pr-29-guide-on-developing-algorithms.md).

### Costs and limits

- **There are more pages to maintain.** Each explanation is therefore only in one place,
  and the list of benchmark sets is generated. The guides are notebooks that run
  whenever the documentation is built, so that outdated code is noticed.
- **Documentation is advice and not protection.** An agent can ignore it. The test
  functions are part of a public package, and language models know many of them. If an
  agent develops algorithms on its own, the environment in which it runs has to enforce
  the rules.

(ep04-preliminary)=

## Preliminary work

This section replaces the draft pull request
[#553](https://github.com/optimagic-dev/optimagic/pull/553). Its goal was that history
plots work the same way for results and log files. We keep its main idea: every local
optimization directly returns a complete `OptimizeResult`. We implement it again because
`main` has changed a lot since then. Reading an `OptimizeResult` from a log is left to
[EP-05](#eeplogging).

(ep04-histories)=

### Complete histories

**Current situation:** Each evaluation is stored as a `HistoryEntry` with parameters,
function value, start and stop time and the task (function, derivative, or both).

**Problems**

- It is not known whether a derivative was a gradient or a Jacobian, or how many free
  parameters the problem had. Both are needed to calculate costs.
- If a problem has separate functions for `fun` and `jac` and both are evaluated
  together, only the time of `fun` is stored. In an example, this was 2.6 instead of
  about 25 milliseconds.
- The time that the optimizer itself needs is not stored. It could only be estimated
  from the gaps between evaluations. These also contain the time that optimagic needs
  and, for parallel evaluations, the time to start the workers.
- Failed evaluations are not marked.

**Proposal**

- `History` gets the fields `n_free` and `solver_type`. Scalar optimizers use gradients;
  least-squares and likelihood optimizers use Jacobians.
- The stop time is taken after all functions were evaluated.
- `overhead` contains the seconds that the optimizer needed before an evaluation, see
  [below](#ep04-record-overhead).
- A [failed evaluation](#ep04-failed-evaluations) is marked as failed.

We do not store how a derivative was calculated. The cost model determines its price, no
matter whether it was a numerical derivative, automatic differentiation or a closed form
solution.

(ep04-record-overhead)=

**How overhead is measured:** Optimizers evaluate functions with the methods of the
internal optimization problem, such as `fun` or `batch_fun`. These methods measure the
time from returning the last result to the optimizer until the optimizer calls one of
them again. The first measurement starts when the optimizer is called.

- The time that optimagic needs, for example for converting parameters, histories, logs,
  callbacks and starting workers, is not part of the overhead.
- For evaluations that were submitted together, the overhead is stored with the first
  one. The others have an overhead of zero. The sum over all entries is therefore the
  total overhead.
- The time after the last evaluation is not stored, because it does not influence when a
  solution was found.
- The time for evaluating nonlinear constraints is not part of the overhead, see
  [below](#ep04-constraint-time).

`History.overhead` is a documented attribute, like `History.start_time`. Everything that
needs the overhead reads it from there, and nothing calculates it from start and stop
times. It is also part of [logs](#eeplogging).

We tried this with a prototype and seven optimizers on a problem with 10 parameters. On
one core, the result was close to the gaps between evaluations. The difference was at
most 4 microseconds per call for fast optimizers. With four cores, `pounders` had an
overhead of 340 milliseconds, about the same as the 330 milliseconds on one core. The
gaps added up to 545 milliseconds, because they contain the start of the workers.

(ep04-constraint-time)=

**Nonlinear constraints:** Optimizers call them directly between two evaluations of the
function. Without a correction, a slow constraint would look like a slow optimizer.
There are two steps:

- **Measuring them is part of this proposal.** optimagic creates the functions for
  constraints and their derivatives that optimizers call. They measure their own run
  time, and it is subtracted from the overhead. It is stored as
  `History.constraint_time`, in the same way as the overhead. We do this now because
  `overhead` is a stable interface: if constraints were separated later, its meaning
  would change.
- **Prices for constraints are postponed.** Until then, cost models ignore the time for
  constraints, and the documentation says so. Prices need decisions that we don't want
  to make now: Is a constraint priced relative to the function? Is it a by-product of
  the function, as in many simulations? Does each evaluation get its own entry in the
  history? They are also not urgent, because only ten of our algorithms support
  nonlinear constraints.

In a prototype with eight optimizers, constraints that take 2 milliseconds increased the
time between evaluations by up to 1.6 seconds in total. After subtracting the time of
the constraints, the overhead of seven optimizers was within 4 milliseconds of a run
with fast constraints. For `ipopt`, it varied more between runs, although all calls were
measured.

(ep04-create-result)=

### One function that creates every `OptimizeResult`

**Current situation:** During a multistart optimization, results of local optimizations
are kept in an internal format and converted at the very end. If an optimization raises
an error, all evaluations are lost.

**Proposal:** One function creates the result of each local optimization. It is used by
`minimize`, by multistart and later for reading logs.

```python
def create_optimize_result(
    problem_info: ProblemInfo,
    history: History,
    final_result: InternalOptimizeResult | None,
) -> OptimizeResult:
    """Create the result of one local optimization.

    ``final_result`` is None if the optimization did not finish.

    """
```

`ProblemInfo` contains everything that is known when the optimization starts:

```python
@dataclass(frozen=True)
class ProblemInfo:
    direction: Direction
    start_params: PyTree
    start_fun: float
    algorithm: str
    solver_type: AggregationLevel

    n_free: int
    """Number of free parameters."""

    n_optimizations: int | None = None
    """Planned number of local optimizations. None without multistart."""
```

For an unfinished optimization, the result is filled as follows. Fields that are not
shown are `None`.

```python
@dataclass
class OptimizeResult:
    # best evaluation so far
    params: PyTree
    fun: float

    # same as for a finished optimization
    start_params: PyTree
    start_fun: float
    algorithm: str
    direction: str
    n_free: int

    # based on the evaluations so far
    history: History | None
    convergence_report: dict[str, Any] | None
    n_fun_evals: int | None
    n_jac_evals: int | None

    finished: bool
    """New: False for an unfinished optimization."""

    success: bool | None
    """False."""

    message: str | None
    """Explains that the optimization did not finish."""
```

`minimize` and `maximize` still raise an error if an optimization fails. `run_benchmark`
uses an internal variant that returns the unfinished result together with the error.

(ep04-algorithm-fixes)=

### Fixes in algorithms

`run_benchmark` relies on algorithms that can turn off their convergence criteria and
collect a history. Several algorithms cannot do this, and others don't respect
`stopping_maxfun` or `stopping_maxiter`. With a limit of 300 evaluations, 23 of 77
algorithms exceeded it by more than 10 percent. They are listed in
[a separate document](ep-04-plan/algorithms-to-fix.md), together with what has to be
changed.

When all algorithms collect a history, the argument `disable_history` of
`mark.minimizer` is not needed anymore and is deprecated.

`run_benchmark` ends runs itself at the [budget and at the target](#ep04-budgets), so
benchmarks no longer depend on algorithms that respect their limits. We fix these
algorithms anyway, because users of `minimize` rely on the limits. For example, the bee
colony algorithm does 80 times as many evaluations as intended. Whether `minimize`
should also enforce `stopping_maxfun` from outside
([#625](https://github.com/optimagic-dev/optimagic/issues/625)) is not part of this
proposal.

(ep04-failed-evaluations)=

### Failed evaluations

**Current situation:** A function can show in three ways that it cannot be evaluated at
a point. optimagic treats them differently:

| **What happens**                               | **`error_handling="raise"`** | **`error_handling="continue"`** |
| ---------------------------------------------- | ---------------------------- | ------------------------------- |
| the function or its derivative raises an error | error                        | replaced by a penalty           |
| a derivative contains `NaN` or infinity        | error                        | error                           |
| the function value is `NaN` or infinity        | passed on to the algorithm   | passed on to the algorithm      |

The penalty is a function value that is worse than the one at the start parameters, with
a slope that leads back to them. The check for derivatives was added because
optimizations ran for a long time without recovering from an undefined derivative.
Function values were never checked.

**Problems**

- **Undefined function values do the same damage as undefined derivatives.** We ran 14
  algorithms without derivatives on three small problems with an undefined region. Of
  the eight that reached the region, four solved fewer problems with `NaN` than with the
  penalty. `scipy_powell` evaluated 36 undefined points in its last 38 evaluations and
  returned `NaN` as parameters.
- **An undefined derivative always ends the optimization**, also with
  `error_handling="continue"`. This typically happens close to a region where the
  function is undefined, for example at the boundary of the stable region of a GARCH
  model. The function value is fine, but a numerical derivative needs points behind the
  boundary.
- **The same value is treated in two ways.** A function value of `NaN` leads to an error
  or the penalty if it is needed for a numerical derivative. It is passed on if the
  algorithm asks for the function value.
- **Algorithms that could cope are not asked.** Ipopt treats a failed function value
  like a rejected step and tries a shorter one. Our new BHHH does the same for values
  and derivatives. BHHH currently catches the error of optimagic to do so. It cannot
  tell an undefined derivative from a bug in the derivative function.
- **Benchmarks with [undefined regions](#ep04-difficulties) would say little.** Every
  run of the 23 algorithms that use derivatives would end at the first undefined point.

**Proposal**

This implements [#726](https://github.com/optimagic-dev/optimagic/issues/726),
[#717](https://github.com/optimagic-dev/optimagic/issues/717) and the second point of
[#575](https://github.com/optimagic-dev/optimagic/issues/575).

- **One definition:** An evaluation fails if the function or its derivative raises an
  error, or if the function value or the derivative is not finite.

- **Algorithms can declare that they cope with failed evaluations:**

  ```python
  @dataclass(frozen=True)
  class AlgoInfo:
      ...
      supports_failed_evaluations: bool = False
      """Whether the algorithm can continue after a failed evaluation."""
  ```

- **Such an algorithm receives a signal** instead of an error or a penalty. For a
  function value, the signal is infinity with the sign that is worse than every other
  value: `inf` in a minimization and `-inf` in a maximization. For a derivative, it is
  an array of `NaN` with the usual shape. The methods that algorithms call don't change.
  A wrapper passes the signal on or translates it to the one of its library.

- **All other algorithms get what `error_handling` says.**

| **What happens**                               | **Without the field, `"raise"`** | **Without the field, `"continue"`** | **With the field, `"raise"`** | **With the field, `"continue"`** |
| ---------------------------------------------- | -------------------------------- | ----------------------------------- | ----------------------------- | -------------------------------- |
| the function or its derivative raises an error | error                            | penalty                             | error                         | signal                           |
| the value or the derivative is not finite      | error                            | penalty                             | signal                        | signal                           |

Three things change. Undefined function values are no longer passed on to algorithms
without the field. An undefined derivative no longer raises an error with `"continue"`.
Algorithms with the field receive the signal.

- **Errors always end the optimization with `"raise"`**, so bugs in a function stay
  visible. A function value or derivative that is not finite at the start parameters
  also raises an error for every algorithm, as today.
- **`error_penalty` has priority.** If a user sets it together with `"continue"`, all
  algorithms get the penalty.
- **Why infinity for values and `NaN` for derivatives?** Infinity has a meaning as a
  function value. Algorithms that compare values reject such a point without special
  code. In our tests, infinity was better than `NaN` for seven algorithms and worse for
  one. For a derivative, no value has such a meaning.
- **Failed evaluations are marked in the history**, see
  [complete histories](#ep04-histories). **Which algorithms get the field**

Documentation and source code decide, not a test. An algorithm gets the field if they
show one of three things:

| **Evidence**                                | **Example**                                                                                        |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| a documented reaction                       | Ipopt tries a shorter step after a failed function value                                           |
| an explicit branch in the source code       | `least_squares` of SciPy shrinks the trust region and repeats the step if residuals are not finite |
| the algorithm only compares function values | Nelder-Mead and many global algorithms only rank points, so infinity is simply the worst value     |

- **Everything else gets no field.** This is the safe default: such an algorithm gets
  the error or the penalty, as today.
- **Values and derivatives are checked separately.** According to the documentation of
  its Python package, Ipopt recovers from a failed function value but ends with an error
  after a failed derivative. An algorithm that uses derivatives only gets the field if
  it copes with both. Whether the wrapper of Ipopt can achieve this is decided during
  the implementation.
- **The evidence is stored.** Each wrapper names the page, or the file and the version
  of the library, next to the field. The guide on errors contains the table of all
  algorithms.
- **The wrapper passes the signal that the library documents.** For example, the Python
  package of Ipopt has its own error for a failed evaluation.
- **Each algorithm with the field keeps one test.** It confirms on one problem that the
  algorithm reaches an undefined region and still solves the problem. It does not
  decide: if it fails, the algorithm gets no field until the reason is known.

**Why not a test of all algorithms?** An earlier version of this proposal ran every
algorithm with the signal and with the penalty and compared the numbers of solved
problems. We tried it with 33 algorithms on three small problems with an undefined
region behind the solution:

- **13 algorithms never reached the region**, so the test said nothing about them. Three
  of them have an explicit branch for values that are not finite: `scipy_ls_trf`,
  `scipy_ls_dogbox` and `fides`.
- **`nag_dfols` solved as many problems with the signal as with the penalty.** Its
  source code treats `NaN` in a step as an error that ends the run.
- **The result depends on the region.** Four algorithms solved fewer problems with the
  signal and none solved more. A region behind the solution favors the penalty, because
  its slope leads back to the start parameters.
- **None of the 20 algorithms that reached the region crashed.**

**Costs and limits**

- **This changes what `minimize` does.** A function that returns `NaN` or infinity
  during an optimization now leads to an error by default if the algorithm does not have
  the field. Users who return infinity on purpose need such an algorithm or
  `error_handling="continue"`. The error message says so.
- With an algorithm that has the field, users no longer get an error if their derivative
  function returns `NaN` by mistake, except at the start parameters.
- A reading can be wrong or become outdated when a library changes. Each field therefore
  names the version that was read, and each algorithm with the field keeps a test.
- Some algorithms without the field could cope. This is the case if neither the
  documentation nor the source code gives a clear answer, which is more likely for
  libraries that are written in C or C++, such as NLopt, pygmo and TAO.

**Alternatives**

- **Keep passing undefined function values on.** This avoids the change in `minimize`,
  but it is the worst of the three ways in our tests, and values and derivatives would
  keep different rules.
- **`NaN` as signal for function values.** It would be the same signal as for
  derivatives. In our tests, it was worse than infinity for seven algorithms.
- **`None` or an object with a flag as signal.** Both are more explicit, but they change
  the type that the internal methods return, and every wrapper would have to handle it.
- **A test of all algorithms decides who gets the field.** It says nothing about
  algorithms that never reach an undefined region, its result depends on where the
  regions are, and the 56 global algorithms would need their own problems with bounds.
  See above for what we found when we tried it.

(ep04-batch-evaluator)=

### One batch evaluator for all parallel optimizers

**Situation before [#684](https://github.com/optimagic-dev/optimagic/pull/684):** A
parallel optimizer evaluates its points with `problem.batch_fun`. The batch evaluator
behind it is always joblib, and `minimize` has no argument to change it. Five algorithms
have an option `batch_evaluator` of their own.

**Problems**

- Users cannot choose how parallel evaluations are done, for example to distribute them
  over several computers.
- `run_benchmark` could only evaluate the points of a batch
  [one after the other](#ep04-parallel-costs) by using internal functions.
- The options of the algorithms are misleading. For `tranquilo` and `tranquilo_ls`, the
  option has no effect. `neldermead_parallel`, `scipy_differential_evolution` and
  `scipy_brute` use it instead of `problem.batch_fun`, which is why they
  [have no history](#ep04-algorithm-fixes).

**Goal:** All parallel optimizers evaluate their points only with `problem.batch_fun`,
and `problem.batch_fun` can use any batch evaluator.

**Proposal**

- **`minimize`, `maximize` and `OptimizeOptions` get the argument `batch_evaluator`.**
  It is the name of a built-in evaluator or a function that follows the protocol
  `om.BatchEvaluator`. The default is `"joblib"`, as today.
  [#684](https://github.com/optimagic-dev/optimagic/pull/684) added it to `minimize` and
  `maximize` and is merged.
- **A new built-in evaluator, `"sequential"`,** evaluates the points one after the other
  and ignores the number of cores. `run_benchmark` uses it. With it, users of `minimize`
  can also find out on a laptop which points a parallel optimizer chooses for a larger
  computer.
- **The option `batch_evaluator` of the five algorithms is removed** without a
  deprecation period. For tranquilo, it never had an effect, and #684 already removed
  it. The other three algorithms used it to evaluate points without `problem.batch_fun`,
  which they no longer do.
- **Multistart and numerical derivatives keep their own option.** They evaluate other
  things in parallel: local optimizations and the function calls of one derivative.

(ep04-parallel)=

### Fast parallel evaluations

**Problem:** The complete history is sent to the worker processes with every parallel
batch. For a trivial function with 10 parameters, a batch of eight evaluations takes 11
milliseconds at the start, 0.5 seconds after 10,000 evaluations and 2.5 seconds after
50,000. Long runs of parallel optimizers therefore take very long.

**Proposal:** Workers only receive what they need to evaluate the function.

(ep04-compat-preliminary)=

### Breaking changes and deprecations

**Deprecations**

| **Before**                                                    | **After**               | **Until version `0.7.0`** |
| ------------------------------------------------------------- | ----------------------- | ------------------------- |
| [some options of algorithms](ep-04-plan/algorithms-to-fix.md) | names that follow EP-03 | old names work            |
| `disable_history` in `mark.minimizer`                         | removed                 | accepted and ignored      |

**Breaking changes**

| **Change**                                                                                                                                      | **Why there is no deprecation period**                                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| A function value of `NaN` or infinity raises an error by default instead of being passed on                                                     | optimizers ran on without recovering; there is a clear error message                                                     |
| With `error_handling="continue"`, an undefined derivative no longer raises an error                                                             | this is what the option promises                                                                                         |
| Algorithms that cope with failed evaluations receive a signal instead of an error or a penalty                                                  | they handle it better than an error or the penalty                                                                       |
| The option `batch_evaluator` of `tranquilo`, `tranquilo_ls`, `neldermead_parallel`, `scipy_differential_evolution` and `scipy_brute` is removed | it had no effect or kept evaluations out of the history; the [argument of `minimize`](#ep04-batch-evaluator) replaces it |

(ep04-existing-projects)=

## Comparison with existing projects

There are good projects for benchmarking optimizers. We looked at the documentation and
parts of the code of the following ones in December 2026, but did not run them:

- [COCO](https://coco-platform.org/) is the standard for global and derivative-free
  optimizers. It contains the BBOB functions and an archive of published results.
- [IOHprofiler](https://iohprofiler.github.io/) has a similar purpose. It contains BBOB
  and other collections of problems for heuristics.
- [OptiProfiler](https://www.optprof.com/) compares derivative-free optimizers on the
  CUTEst problems from S2MPJ.
- [Benchopt](https://benchopt.github.io/) is a framework to which users add their own
  problems and methods. Most of its applications are in machine learning.

**optimagic is the right place for this.** A fair comparison needs to know what an
optimizer evaluated: function values, gradients or Jacobians, one at a time or in
parallel. optimagic already has the right architecture for this: every algorithm
evaluates the problem through the same interface, which records what was evaluated. What
does not work reliably yet can be fixed without changing this design and is part of the
[preliminary work](#ep04-preliminary). Benchmark functions can therefore stay simple:
they only calculate values and derivatives. OptiProfiler, for example, only passes a
scalar function to the optimizers. It cannot compare least-squares, likelihood and
scalar optimizers fairly or take the costs of derivatives into account.

The same interface makes it possible to measure the time that each optimizer needs
between evaluations. This is the basis for the most important difference to all other
projects: [cost models](#ep04-cost-models) that show which optimizer is best for a
function of a given duration.

| **What we need**                                    | **COCO**                            | **OptiProfiler**                | **Benchopt**                    |
| --------------------------------------------------- | ----------------------------------- | ------------------------------- | ------------------------------- |
| Smooth problems                                     | a few                               | yes                             | written by users                |
| Problems with many local minima                     | yes                                 | some                            | written by users                |
| Constraints                                         | separate set                        | yes, all types                  | written by users                |
| Least-squares and likelihood structure              | not found                           | not found                       | written by users                |
| Optimizers that use derivatives                     | not available in Python             | derivatives are not passed on   | yes                             |
| Costs of derivatives                                | not found                           | not found                       | only as part of the run time    |
| Best optimizer for a given duration of the function | not found                           | not found                       | only by running such a function |
| Noise, rounding, failures                           | noise                               | yes, more than in this proposal | written by users                |
| Performance profiles                                | runtime profiles, which are similar | yes, for several tolerances     | not found                       |
| New plots without running again                     | yes                                 | yes                             | yes                             |
| Merging results of several runs                     | several optimizers in one report    | not found                       | yes                             |
| Training, validation and test functions             | not found                           | not found                       | only for data, not for problems |

"Not found" means that we did not find it, not that it is impossible.

**Some parts of this proposal exist elsewhere.** OptiProfiler has profiles for several
tolerances and many ways to make problems more difficult. We use the other projects as a
source of ideas and to check our results. For someone who only wants to compare
derivative-free optimizers for scalar functions, OptiProfiler is a good choice today.
The how-to guide mentions this.

(ep04-rewriting)=

### Rewriting problems instead of using other packages

We rewrite the problems from CUTEst, BBOB and SciPy instead of loading them from other
packages. The reasons are:

- **Rust:** We implement all functions in [Rust](#ep04-rust), because speed is important
  for large benchmarks.
- **Structure:** Our functions return residuals or likelihood contributions and provide
  the derivatives that each type of optimizer needs.
- **Information:** We have to store start regions for each problem, and the family, the
  group and the version of each function.
- **No dependencies:** Results do not change because another package changed.
- **Correct definitions:** We test each function against the original. The developers of
  OptiProfiler
  [found ten problems](https://www.optprof.com/latest/user/problem_libraries/s2mpj.html)
  in S2MPJ that differ from the CUTEst problems with the same names.

The disadvantage is the [amount of code](#ep04-costs-of-sets). Most of it is written by
agents and tested automatically against the original.

(ep04-licenses)=

### Licenses

The licenses allow this. optimagic has an MIT license.

| **Source**                                           | **License**                           | **What we use**                                 |
| ---------------------------------------------------- | ------------------------------------- | ----------------------------------------------- |
| [CUTEst problem files](https://github.com/ralna/SIF) | BSD, 3 clauses                        | definitions of problems                         |
| [S2MPJ](https://github.com/GrattonToint/S2MPJ)       | BSD, 3 clauses                        | values for tests                                |
| [COCO](https://github.com/numbbo/coco)               | BSD, 3 clauses, with a few exceptions | definitions of BBOB functions, values for tests |
| [BenDFO](https://github.com/POptUS/BenDFO)           | BSD, 3 clauses                        | definitions of the Moré-Wild problems           |
| [SciPy](https://github.com/scipy/scipy)              | BSD, 3 clauses                        | definitions of global test functions            |
| [PyCUTEst](https://github.com/jfowkes/pycutest)      | GPL, version 3                        | nothing                                         |

- **Attribution:** A rewritten function can count as a modified version of the original.
  The BSD license then requires that we include the copyright notice and the text of the
  license. We add a file with the notices of CUTEst, COCO, BenDFO and SciPy to optimagic
  and optimagic-rust, both to the repositories and to the packages. The existing sets
  need this as well. The documentation of each function names its source.
- **Exceptions in COCO:** Some files have an LGPL or GPL license, for example a data
  structure for problems with several objectives. We don't need any of them.
- **PyCUTEst:** Its code must not be copied into optimagic, because the GPL is not
  compatible with distributing it under our license.
- **Other sources:** If the definition of a problem is taken from elsewhere, for example
  because it contains a data set, its license is checked and stated in the list of
  problems before the function is implemented. If the license is unclear, the problem is
  replaced by another one.

(ep04-open-questions)=

## Open questions

1. **Is `2000 * sqrt(n + 1)` the right budget for all sets?** We only tested it with
   local optimizers on least-squares problems with at most 120 parameters.
   [Number 13](ep-04-plan/pr-13-budgets.md) of the plan repeats the test when the global
   sets exist.
1. **Should the parameters be removed from the history by default?** The alternative is
   to keep them and accept large files.
1. **Which point do we judge for noisy problems?** An optimizer can evaluate a very good
   point without noticing it. The alternative to judging all evaluated points is to
   judge only the returned one, with
   [`judged_point="returned"`](#ep04-convergence-criteria). Runs would then also not be
   ended at the target.
1. **How do we keep imports and compilation out of the recorded overhead?** They can
   happen in the first run of an optimizer. `run_benchmark` could do a short run before
   that is not recorded.
1. **What do second derivatives cost?** This has to be decided when
   [#761](https://github.com/optimagic-dev/optimagic/pull/761) is merged.
1. **How large must an improvement on the validation set be?** A high minimum rejects
   real improvements, a low one accepts noise. We suggest to start with 10 percent and
   to change this based on the first projects.
1. **When is a test set used up?** Strictly speaking, after one use. This is not
   realistic with few functions. An alternative is to record every use in the
   documentation and to add new test functions when sets grow.

(ep04-plan)=

## Implementation

The work is divided into about 60 pull requests. Each of them can be done by one person
or agent, and can be reviewed and merged on its own. They are described in a
[separate plan](ep-04-plan/plan.md). It has 39 numbers with one document each, and some
numbers consist of several pull requests.

This proposal explains what we change and why. The plan is written for agents. It
contains more examples, background information and tests.

## References

- Bartz-Beielstein, Doerr, van den Berg, Bossek et al. (2020),
  [Benchmarking in Optimization: Best Practice and Open Issues](https://arxiv.org/abs/2007.03488)
- Baydin, Pearlmutter, Radul and Siskind (2018),
  [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767)
- Beiranvand, Hare and Lucet (2017),
  [Best practices for comparing optimization algorithms](https://arxiv.org/abs/1709.08242)
- Bertran, Roth and Wu (2026),
  [What Fits (Into Few Tokens) Doesn't Overfit: Compression and Generalization in ML Research Agents](https://arxiv.org/abs/2606.11045)
- Birattari, Zlochin and Dorigo (2006),
  [Towards a theory of practice in metaheuristics design: a machine learning perspective](https://www.numdam.org/articles/10.1051/ita:2006009/)
- Cameron, Gelbach and Miller (2008),
  [Bootstrap-based improvements for inference with clustered errors](https://www.nber.org/system/files/working_papers/t0344/t0344.pdf)
- Cameron and Miller (2015),
  [A practitioner's guide to cluster-robust inference](https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf)
- Cartis and Roberts (2019),
  [A derivative-free Gauss-Newton method](https://arxiv.org/abs/1710.11005)
- Dahl, Schneider, Nado, Agarwal et al. (2023),
  [Benchmarking Neural Network Training Algorithms](https://arxiv.org/abs/2306.07179)
- De Nobel, Ye, Vermetten, Wang, Doerr and Bäck (2024),
  [IOHexperimenter: Benchmarking Platform for Iterative Optimization Heuristics](https://arxiv.org/abs/2111.04077)
- Demšar (2006),
  [Statistical comparisons of classifiers over multiple data sets](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf)
- Dolan and Moré (2002),
  [Benchmarking optimization software with performance profiles](https://arxiv.org/abs/cs/0102001)
- Dwork, Feldman, Hardt, Pitassi, Reingold and Roth (2015),
  [Generalization in adaptive data analysis and holdout reuse](https://arxiv.org/abs/1506.02629)
- Eggensperger, Lindauer and Hutter (2019),
  [Pitfalls and Best Practices in Algorithm Configuration](https://arxiv.org/abs/1705.06058)
- Fleming and Wallace (1986),
  [How not to lie with statistics: the correct way to summarize benchmark results](https://dl.acm.org/doi/10.1145/5666.5673)
- Gould and Scott (2016),
  [A note on performance profiles for benchmarking software](https://centaur.reading.ac.uk/74694/1/perform_toms.pdf)
- Graham, Leyton-Brown and Roughgarden (2023),
  [Formalizing Preferences Over Runtime Distributions](https://arxiv.org/abs/2205.13028)
- Gratton and Toint (2024),
  [S2MPJ and CUTEst optimization problems for Matlab, Python and Julia](https://arxiv.org/abs/2407.07812)
- Hansen, Auger, Brockhoff, Tušar and Tušar (2016),
  [COCO: Performance Assessment](https://arxiv.org/abs/1605.03560)
- Hesterberg (2015),
  [What teachers should know about the bootstrap](https://arxiv.org/abs/1411.5279)
- Huang, Ragonneau and Zhang (2026),
  [OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf)
- Hutter, Hoos, Leyton-Brown and Stützle (2009),
  [ParamILS: An Automatic Algorithm Configuration Framework](https://arxiv.org/abs/1401.3492)
- Ibragimov and Müller (2010),
  [t-statistic based correlation and heterogeneity robust inference](https://www.princeton.edu/~umueller/tstat.pdf)
- Koch, Berthold, Pedersen and Vanaret (2022),
  [Progress in mathematical programming solvers from 2001 to 2020](https://arxiv.org/abs/2206.09787)
- Kudela (2023),
  [The Evolutionary Computation Methods No One Should Use](https://arxiv.org/abs/2301.01984)
- Le Digabel and Wild (2015),
  [A taxonomy of constraints in simulation-based optimization](https://arxiv.org/abs/1505.07881)
- López-Ibáñez and Stützle (2014),
  [Automatically improving the anytime behaviour of optimisation algorithms](https://doi.org/10.1016/j.ejor.2013.10.043)
- López-Ibáñez, Vermetten, Dreo and Doerr (2024),
  [Using the Empirical Attainment Function for Analyzing Single-objective Black-box Optimization Algorithms](https://arxiv.org/abs/2404.02031)
- Moré and Wild (2009),
  [Benchmarking derivative-free optimization algorithms](https://www.mcs.anl.gov/~wild/dfo/benchmarking/ceperf.pdf)
- Moreau et al. (2022),
  [Benchopt: Reproducible, efficient and collaborative optimization benchmarks](https://arxiv.org/abs/2206.13424)
- NIST,
  [Statistical Reference Datasets: Nonlinear Regression](https://www.itl.nist.gov/div898/strd/nls/nls_info.shtml)
- Porcelli and Toint (2017),
  [A note on using performance and data profiles for training algorithms](https://arxiv.org/abs/1711.09407)
- Shi, Xuan, Oztoprak and Nocedal (2023),
  [On the numerical performance of derivative-free optimization methods based on finite-difference approximations](https://arxiv.org/abs/2102.09762)
- Van Stein and Bäck (2024),
  [LLaMEA: A Large Language Model Evolutionary Algorithm for Automatically Generating Metaheuristics](https://arxiv.org/abs/2405.20132)
- [SOLAR](https://arxiv.org/abs/2406.00140), a collection of simulation-based benchmark
  problems
