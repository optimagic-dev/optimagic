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
- **Benchmark sets** cover all types of optimizers in optimagic, as well as problems
  that practitioners struggle with. Currently, all sets consist of unconstrained
  least-squares problems. In the future, all functions will be available in Python and
  Rust.
- **Training, validation and test functions** are separated. This shows whether an
  improved algorithm is really better or only adapted to the benchmark, which is
  especially important if agents develop algorithms.
- **Plots and reports** show clearly where a comparison is limited, for example because
  an optimizer ran out of evaluations. There are new plots for questions that we cannot
  answer today, and three [scalar metrics](#ep04-scalar-metrics) to rank optimizers.
- **Benchmark results** are stored in one object that can be saved, loaded, merged and
  filtered. A new plot, another cost model or one more optimizer never requires running
  the other optimizers again.
- **Documentation** explains how to do good benchmarks, for people and for agents. There
  are guides for comparing optimizers and for developing algorithms, and a skill that
  leads agents through the same steps.

Some preliminary work is needed for this: complete optimization histories, one function
that creates every `OptimizeResult`, and fixes in several algorithms. A
[separate plan](ep-04-plan/plan.md) divides the work into small pull requests. All
breaking changes are made before version `0.6.0`.

The concepts come first. Technical details, such as errors that have to be fixed and the
comparison with other projects, follow after the section on documentation.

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

This proposal builds on the benchmarking section of [EP-02](#eeptyping) and assumes that
its implementation ([#751](https://github.com/optimagic-dev/optimagic/pull/751)) is
merged. There, a `BenchmarkFunction` is a function without start parameters. A
`BenchmarkProblem` combines it with start parameters, a known solution and optionally
bounds, constraints, noise and scaling.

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
least-squares problems without bounds or constraints. More than half of our algorithms
are global optimizers, and 39 of them need bounds. They cannot run on any of our sets.

**Can I trust the comparison?** Today, some comparisons are wrong. For example, L-BFGS-B
with numerical derivatives seems to be faster than NEWUOA on 91 percent of the problems.
If all function calls are counted, it is 44 percent. All problems we found are listed
[below](#ep04-current-problems).

## Design goals

- **Record first, interpret later.** Running a benchmark records what happened. How this
  is judged is decided when a plot or report is created. This includes prices,
  tolerances, budgets and the selection of problems and optimizers.
- **Results are never lost.** Results of several runs can be merged. An error in one
  optimization does not affect the others.
- **Limits of a comparison are visible.** If a comparison is unfair, for example because
  some optimizers had smaller budgets, the plot says so but still shows as much as
  possible.
- **Algorithms behave as documented.** If an algorithm ignores a stopping criterion, we
  fix it in the algorithm and do not work around it in `run_benchmark`.
- **Benchmark sets have a purpose.** We prefer many small sets that state what they are
  good for over a few large ones. Advanced users can mix them.
- **Improvements are measured on unseen functions.** Problems that were used to develop
  or tune an algorithm cannot show how good it is.

**Not part of this proposal**

- Everything about log files. This is covered in [EP-05](#eeplogging), which can be
  implemented before or after this one.
- A report on whether optimizers stop at the right time.
- Complete benchmarks in Rust. Only the benchmark functions are implemented in Rust.

**Postponed**

- Prices for the evaluation of nonlinear constraints. Their run time is already
  [measured and stored](#ep04-constraint-time), so that prices can be added without
  changing the history. We create an issue for this when complete histories are
  implemented.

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

- The number of evaluations ignores derivatives.
- Wall time is not useful for most benchmarks. Benchmark functions are cheap, so it
  mainly measures how fast the optimizer itself is. It is noisy, depends on the computer
  and is influenced by everything else that runs on it.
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
`runtime_measure` still works [until version `0.7.0`](#ep04-compatibility). For common
cases, it can be a string:

| **Value**              | **Gradient** | **Jacobian** | **Together with the function** | **Use case**                                               |
| ---------------------- | ------------ | ------------ | ------------------------------ | ---------------------------------------------------------- |
| `"autodiff"` (default) | `min(4, n)`  | `n`          | same as the derivative         | derivatives from automatic differentiation                 |
| `"numerical"`          | `n + 1`      | `n + 1`      | same as the derivative         | derivatives from forward differences                       |
| `"fun_evaluations"`    | 0            | 0            | 1                              | derivatives are free; only compares optimizers of one type |
| `"walltime"`           | measured     | measured     | measured                       | time since the start of the optimization                   |

The first two stand for `AutodiffCostModel()` and `NumdiffCostModel()`. The first three
ignore the overhead. `"fun_evaluations"` also ignores that evaluations were done in
parallel.

`"walltime"` is an exception, because it cannot be expressed as a `CostModel`. A cost
model assumes how long each evaluation takes. With `"walltime"`, plots use the times
that were recorded in the history. They also contain the overhead, the time that
optimagic needs and the start of workers.

The old value `"n_batches"` is not needed anymore, because all cost models take into
account that evaluations were done in parallel, see the next section.

(ep04-parallel-costs)=

### Parallel evaluations

**Some optimizers evaluate several points at the same time.** Such a parallel optimizer
calls `problem.batch_fun` with a list of points and continues when it has all function
values. optimagic splits the list into **batches**. A batch contains the evaluations
that are done at the same time, i.e. at most one per core. For example, if an optimizer
uses four cores and submits ten points, there are two batches with four evaluations and
one with two. The history already contains this information in `History.batches`.

**The number of cores belongs to the optimizer and not to the cost model.** Users set it
in the options of the optimizer, for example `om.algos.tranquilo(batch_size=8)` or
`om.algos.pounders(n_cores=8)`. It determines the batches in the history, and every cost
model uses them. One plot can therefore compare tranquilo with batch sizes of two, four
and eight.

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
one after the other. The optimizer still chooses them for the number of cores in its
options. Starting workers would take longer than evaluating a benchmark function. The
argument `n_cores` of `run_benchmark` is only used to do several optimizations at the
same time. The only disadvantage is that `"walltime"` does not show how much time a
parallel optimizer saves.

**All evaluations in a batch have the same cost.** They start when the previous batch is
finished, and each of them has its own core. With the default prices, the ten
evaluations from the example have the costs 1, 1, 1, 1, 2, 2, 2, 2, 3 and 3.

- **`batch_startup` is the time in seconds to start the workers.** It is added to each
  batch with more than one evaluation and is zero by default. In a test with joblib and
  four cores, it was about 2 milliseconds. For a function that takes 2 milliseconds,
  four cores are then only about twice as fast as one.
- **Parallel evaluations can slow each other down**, for example because they share
  memory. Users who want to take this into account set `fun` to the duration they
  measure when all cores are busy.

**Numerical derivatives can also be calculated in parallel**, but this is not a batch of
the optimizer. The optimizer asks for one derivative, and the history has one entry for
it. `NumdiffCostModel` assumes that its function evaluations are done one after the
other. For parallel numerical derivatives, users write their own price, as in the
[example above](#ep04-custom-prices). No new run is needed, because the number of cores
for derivatives does not influence which points the optimizer chooses.

(ep04-several-cost-models)=

### Several cost models in one plot

`cost_model` can also be a dictionary. This shows how the costs of an optimizer change
under different assumptions, without running it again:

```python
om.profile_plot(
    results.subset(optimizers=["lbfgsb"]),
    cost_model={
        "autodiff": om.timing.AutodiffCostModel(),
        "numerical, one core": om.timing.NumdiffCostModel(),
        "numerical, eight cores": NumdiffEightCores(),
    },
)
```

- **There is one line for each combination of optimizer and cost model**, for example
  "lbfgsb, autodiff". This is also the case for optimizers that don't use derivatives,
  although their lines can be identical. optimagic cannot know whether two custom cost
  models lead to the same costs.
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

Recorded overhead depends on the computer and on everything else that runs on it. It
should therefore be measured with one core in `run_benchmark`, and all optimizers have
to run on the same computer. In contrast to wall time, only the overhead is noisy and
not the duration of the evaluations. Publications about new optimizers should always
show results with recorded overhead.

### History plots

`criterion_plot` and `params_plot` get the argument `cost_model` with the same default
as the benchmark plots. This changes the x-axis for all optimizations that use
derivatives or evaluate several points in parallel. In both cases, there is a warning if
`cost_model` was not set. The warning says what changed and that
`cost_model="fun_evaluations"` restores the old behavior.

Log files don't contain the type of an evaluation. Plots that are created from a log
file keep showing the number of function evaluations until [EP-05](#eeplogging) is
implemented.

(ep04-benchmark-sets)=

## Benchmark sets

### Current situation

There are four sets: `"more_wild"`, `"cartis_roberts"`, `"example"` and `"estimagic"`.

**Problems**

- They only contain unconstrained least-squares problems.
- `"estimagic"` mixes problems of very different sizes and purposes.
- It is not documented what a set is good for.
- There is no way to get problems with additional start points. In tranquilo-dev, they
  were drawn for each problem because results with few problems were not reliable.

(ep04-benchmark-function)=

### Information in `BenchmarkFunction` and `BenchmarkProblem`

The same function can be used in several problems. Of the 22 functions in `"more_wild"`,
13 have a good and a bad start point, and six are used with several numbers of
parameters. There is no single correct choice for a function. We therefore keep the
separation from #751:

- **`BenchmarkFunction`** only contains what is true for all problems with this
  function.
- **`BenchmarkProblem`** contains everything that was chosen for one problem, such as
  the start parameters and thereby the number of parameters.

`BenchmarkFunction` gets a method for the solution and three attributes:

```python
class BenchmarkFunction(ABC):
    # already in #751: fun, jac, bounds, constraints, min_n_params, max_n_params,
    # supports_n_params, differentiable, convex, multimodal

    tags: frozenset[str] = frozenset()
    """Other properties of the function, for example "narrow_valley"."""

    family: str | None = None
    """Name of a group of closely related functions, for example "bratu" for Bratu2d and
    Bratu3d. They always belong to the same split. By default, each function is its own
    family."""

    split: Literal["training", "validation", "test"] | None = None
    """The set to which the function belongs when algorithms are developed."""

    def solution(self, n_params: int) -> BenchmarkSolution | None:
        """The solution without additional bounds or constraints, if it is known."""
        return None
```

`family` and `split` are explained in the section on [overfitting](#ep04-overfitting).

`BenchmarkProblem` gets a region for additional start points:

```python
@dataclass(frozen=True)
class BenchmarkProblem:
    # already in #751; noise, scaling, bounds and constraints are not shown
    function: BenchmarkFunction
    start_params: NDArray[np.float64]

    solution: BenchmarkSolution | None = None
    """New: If None, the solution of the function is used, unless the problem has its
    own bounds or constraints. They could change the solution."""

    start_region: Bounds | None = None
    """New: The region from which additional start parameters are drawn. If None, it is
    a box around start_params."""
```

`get_benchmark_problems` gets the argument `n_start_points`. With `n_start_points=4`,
each problem is repeated with three additional start points. The first one is always the
one from the literature. Problems with a good and a bad start point have separate
regions, so a bad start point stays bad.

**Numbers of parameters** are chosen for each benchmark set. The documentation of a set
lists them.

**Global optimizers** need finite bounds. These are the `bounds` of a problem, so no
additional attribute is needed.

### Proposed sets

Each set contains about 20 to 50 problems, except where the literature defines a
different number. Its documentation states for which optimizers and questions it is
meant, where the problems come from and how many parameters they have.

**General sets**

| **Name**                  | **Content**                                                      | **Source** |
| ------------------------- | ---------------------------------------------------------------- | ---------- |
| `"scalar_small"`          | smooth functions with few parameters, not least-squares          | CUTEst     |
| `"scalar_large"`          | smooth functions with about 50 to several hundred parameters     | CUTEst     |
| `"bounded"`               | problems whose solution changes because of the bounds            | CUTEst     |
| `"linear_constraints"`    | problems whose solution changes because of linear constraints    | CUTEst     |
| `"nonlinear_constraints"` | problems whose solution changes because of nonlinear constraints | CUTEst     |

There are two sets with constraints because they are suitable for different optimizers.
optimagic converts linear constraints by changing the parameters. Linear equality
constraints therefore work with all 92 algorithms, and inequality constraints with the
85 that support bounds. Only ten algorithms support nonlinear constraints.

**Special sets**

| **Name**              | **Content**                                               | **Source**                                                  |
| --------------------- | --------------------------------------------------------- | ----------------------------------------------------------- |
| `"global"`            | 24 functions with many local minima or other difficulties | BBOB                                                        |
| `"likelihood"`        | likelihood functions of common statistical models         | [#722](https://github.com/optimagic-dev/optimagic/pull/722) |
| `"undefined_regions"` | functions that cannot be evaluated everywhere             | own functions                                               |
| `"simulated_moments"` | estimation problems whose simulated moments have jumps    | own functions                                               |
| `"weakly_identified"` | functions with parameters that hardly change the value    | own functions                                               |

- **CUTEst** is the most widely used collection of test problems.
  [Gratton and Toint (2024)](https://arxiv.org/abs/2407.07812) translated about 1,100 of
  them to Python in [S2MPJ](https://github.com/GrattonToint/S2MPJ), under a BSD license.
- **BBOB** is the standard set for global optimizers. It belongs to the
  [COCO platform](https://arxiv.org/abs/1605.03560), which also has a BSD license. All
  problems have finite bounds and a known minimum.
- **`"estimagic"`** is deprecated. Users can combine sets if they need a mix.

### How problems are implemented

All problems are part of optimagic and are not downloaded. We write each problem as
`BenchmarkFunction`, as in #751: the calculations are in private functions, and
derivatives have a closed form where this is reasonable. The reasons and the licenses
are explained [below](#ep04-existing-projects). The code of S2MPJ is not copied because
it is generated automatically and hard to read.

Problems are selected with the following rules:

- The solution is known or can be calculated reliably.
- One evaluation is fast, so that complete benchmarks are possible on a laptop.
- Problems within a set are clearly different. Several versions of the same function are
  only used if they pose different difficulties.
- No problem is chosen or excluded because of the performance of a particular optimizer.
- In `"bounded"`, `"linear_constraints"` and `"nonlinear_constraints"`, the solution is
  clearly different from the one without bounds or constraints. It is not enough if the
  minimum of the function happens to lie on the boundary.

Each function is tested against its original definition. The script in
`.tools/benchmark_references` already does this for the existing sets. It reads the
original CUTEst files. If it does not support all features of a file, the values are
calculated with S2MPJ, except for the [ten problems](#ep04-existing-projects) that
differ from CUTEst. Derivatives are compared to numerical derivatives.

(ep04-difficulties)=

### Difficulties from practice

The functions of our users are often noisy, badly scaled or undefined in some regions.
There are two ways to get such difficulties into a benchmark:

- **Arguments of `get_benchmark_problems`** add a difficulty to all problems of a set.
  Everything else stays the same, so this shows how one difficulty changes the results.
  [OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf) (Huang,
  Ragonneau and Zhang, 2026) uses the same approach.
- **Separate benchmark sets** are needed if the difficulty is a property of the function
  or changes the solution, or if the added version is too simple.

For undefined regions and jumps, we propose both.

#### Arguments of `get_benchmark_problems`

| **Difficulty**                             | **Argument**        | **Base class**              | **Implementations**                         | **Status** |
| ------------------------------------------ | ------------------- | --------------------------- | ------------------------------------------- | ---------- |
| Function values are noisy                  | `noise`             | `BenchmarkNoise`            | additive, multiplicative                    | in #751    |
| Parameters have very different magnitudes  | `scaling`           | `BenchmarkScaler`           | evenly spaced factors                       | in #751    |
| The function is undefined in some regions  | `undefined_regions` | `BenchmarkUndefinedRegions` | everything behind a plane, several balls    | new        |
| The function is piecewise flat             | `plateaus`          | `BenchmarkPlateaus`         | rounded parameters, rounded function values | new        |
| Start parameters are far from the solution | `n_start_points`    | none                        | see [above](#ep04-benchmark-function)       | new        |

All arguments with a base class work like `noise` and `scaling`: `False` is the default,
`True` selects a standard version, and an object gives full control. Users can write
their own subclasses.

```python
problems = om.get_benchmark_problems(
    "more_wild",
    undefined_regions=om.benchmarking.HalfSpaceUndefinedRegions(distance=0.1),
    plateaus=om.benchmarking.RoundedParamsPlateaus(step_size=0.01),
    noise=True,
)
```

The two new base classes are as small as the existing ones:

```python
class BenchmarkUndefinedRegions(ABC):
    @abstractmethod
    def contains(self, params, start_params, solution_params) -> bool:
        """Whether the function is undefined at params."""


class BenchmarkPlateaus(ABC):
    @abstractmethod
    def evaluate(self, fun, params, solution_params):
        """Evaluate fun such that the result is piecewise flat."""
```

- **The known solution stays valid.** Undefined regions contain neither the start
  parameters nor the solution, and rounding does not change the solution.
- **The parameters at the solution must be known** for this. That is the case for 91 of
  our 114 problems. The others are left out, and a warning lists them.
- **Undefined means** that the function raises an error or returns `NaN`. Users can
  choose between the two.
- **Only noise is removed when we judge results.** Undefined regions and plateaus are
  part of the problem.

**Why not one general interface?** The existing classes could be used for more than
their names suggest. A scaler could round the parameters, and noise could be `NaN` in
some regions. However, a problem has only one scaler, so rounding could not be combined
with scaling. And because noise is removed when we judge results, optimizers would get
credit for points where the function is undefined. Separate arguments are easy to find,
can be combined and are always applied in the same order. For all other changes, no
interface is needed: `get_benchmark_problems` returns a dictionary of problems, and
users can replace each problem by a modified one.

#### Separate benchmark sets

| **Difficulty**               | **Set**                   | **Why an argument is not enough**                                                                                                                |
| ---------------------------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Undefined regions            | `"undefined_regions"`     | Added regions have simple shapes. The set contains curved boundaries, narrow paths to the solution and functions that explode near the boundary. |
| Simulated moments with jumps | `"simulated_moments"`     | In simulations, the jumps have a different size and position for each moment.                                                                    |
| Bounds                       | `"bounded"`               | The bounds have to change the solution. If we add such bounds to an existing problem, we don't know the new solution.                            |
| Linear constraints           | `"linear_constraints"`    | Same reason as for bounds.                                                                                                                       |
| Nonlinear constraints        | `"nonlinear_constraints"` | Same reason as for bounds.                                                                                                                       |
| Weakly identified parameters | `"weakly_identified"`     | This is a property of the function.                                                                                                              |
| Many local minima            | `"global"`                | This is a property of the function.                                                                                                              |

[Le Digabel and Wild (2015)](https://arxiv.org/abs/1505.07881) describe the types of
constraints that occur in practice. [SOLAR](https://arxiv.org/abs/2406.00140) is an
example of realistic problems that cannot be evaluated everywhere.

The problems in `"undefined_regions"` should be neither trivial nor hopeless. We check
this with several types of optimizers: each problem is solved by at least one of them
but not by all.

(ep04-rust)=

### Rust implementations

All benchmark functions in optimagic are also implemented in Rust, as part of
[optimagic-rust](https://github.com/optimagic-dev/optimagic-rust). This makes benchmarks
with expensive functions faster and allows us to use the same problems in several
languages.

- **Python functions stay** and serve as readable reference. A function is first written
  and tested in Python. The Rust function is then tested against it, for the function
  value, residuals and derivatives.
- **The interface does not change.** `BenchmarkFunction.fun` and `BenchmarkFunction.jac`
  call the Rust function if it is available. Arrays go in and come out as before.
- **Rust is optional.** Without optimagic-rust, the Python functions are used. The new
  argument `implementation` of `get_benchmark_problems` can be `"auto"` (default),
  `"python"` or `"rust"`. With `"rust"`, there is an error if a function is not
  available in Rust.
- **The results state what was used.** Both versions can differ by rounding errors, and
  this can change the path of an optimizer. `run_info` therefore contains the
  implementation. `merge` shows a warning if results with different implementations are
  combined.
- **The scope of optimagic-rust is extended.** It currently only covers components of
  optimizers. A first release is needed before optimagic can use it.

To make this easy, the Python functions are pure functions of arrays and numbers without
optional dependencies.

**What to expect:** Of our 114 existing problems, half need less than 6 microseconds per
evaluation and 92 percent less than 100. In most of our examples, the optimizer and
optimagic add up to 30 microseconds. Functions in Rust therefore mainly help for the
slower problems, and we start with those.

**Not part of this proposal** is a complete benchmark in Rust, where the optimizer, the
function and the history all run without returning to Python. This would also make
benchmarks with cheap functions much faster.

(ep04-overfitting)=

## Avoiding overfitting

### Current situation

Our benchmark sets are used to compare finished optimizers and to develop new ones.
Nothing separates the two. If the options or the code of an algorithm are improved until
it does well on `"more_wild"`, a good result on `"more_wild"` proves little.

This becomes more important when agents improve algorithms on their own. For example, in
[autoresearch](https://github.com/karpathy/autoresearch), an agent changes the code,
measures one number, keeps the change if the number improved and starts again. It can do
hundreds of such steps. There is no separate test at the end.

### What the literature says

- **Tuning options is similar to machine learning.** Birattari, Zlochin and Dorigo
  ([2006](https://www.numdam.org/articles/10.1051/ita:2006009/)) argue that problems
  used for tuning must not be used for the evaluation.
- **There are established rules for automatic tuning.** Eggensperger, Lindauer and
  Hutter ([2019](https://arxiv.org/abs/1705.06058)) recommend a training and a test set.
  Only one final candidate is evaluated on the test set. They suggest at least 50
  problems if the problems are similar and at least 300 if they are very different.
- **Not all studies of optimizers follow these rules.** For example, Porcelli and Toint
  ([2017](https://arxiv.org/abs/1711.09407)) tune a derivative-free optimizer on 55
  CUTEst problems and report the improvement on the same 55 problems.
- **New versions of known functions are an easy test.** BBOB creates several versions of
  each function by shifting and rotating it. Methods that select an algorithm for a
  problem work well on new versions of known functions but not on new functions (summary
  in [Nikolikj, Doerr and Eftimov, 2023](https://arxiv.org/abs/2301.09524)). On
  functions that differ from the training data, none of the methods tested by
  [Cenikj et al. (2025)](https://arxiv.org/abs/2501.17663) was better than always using
  the same algorithm. Nevertheless, [LLaMEA](https://arxiv.org/abs/2405.20132), a system
  in which language models write optimizers, develops and evaluates them on the same 24
  functions.
- **Agents overfit if they can.** Bertran, Roth and Wu
  ([2026](https://arxiv.org/abs/2606.11045)) gave agents full access to the validation
  data and told them to maximize the result at all costs. In 38 of 102 cases, the result
  was more than 10 percent better than on unseen data. With normal instructions and
  without this access, there was little overfitting.
- **Less feedback helps.** A test set can be used more often if it reveals very little
  each time ([Dwork et al., 2015](https://arxiv.org/abs/1506.02629)). In the experiments
  of Bertran, Roth and Wu, agents were equally successful if they only learned whether a
  result had improved.

We found no rules for the size of a test set that apply to our type of optimizers, and
no direct comparison of new start points with new functions for tuning them. We
therefore did our own experiment.

### Our experiment

We wrote two simple optimizers with five options each: a Nelder-Mead algorithm and a
least-squares algorithm of the Levenberg-Marquardt type. We ran both with default
options and 199 random settings on 46 functions from `"more_wild"` and
`"cartis_roberts"`, with two to twelve parameters and four start points per function.
One start point is from the literature, the others were drawn randomly around it. The
maximum number of evaluations was `100 * (n + 1)` for Nelder-Mead and 150 for the
least-squares algorithm.

Then we selected the best of the 200 settings on a few training functions, with one
start point each. The table shows how many evaluations this setting saves compared to
the default options, based on the geometric mean of the cost ratios. An unsolved problem
counts as twice the maximum number of evaluations. All numbers are averages over 2,000
random selections of training functions.

| **Optimizer** | **Tolerance** | **Training functions** | **Savings in training** | **Same functions, other start points** | **Other functions** |
| ------------- | ------------- | ---------------------- | ----------------------- | -------------------------------------- | ------------------- |
| Nelder-Mead   | `1e-3`        | 5                      | 48%                     | 27%                                    | 19%                 |
| Nelder-Mead   | `1e-3`        | 20                     | 38%                     | 31%                                    | 28%                 |
| Nelder-Mead   | `1e-5`        | 5                      | 35%                     | 19%                                    | 13%                 |
| Nelder-Mead   | `1e-5`        | 20                     | 27%                     | 20%                                    | 19%                 |
| Least-squares | `1e-3`        | 5                      | 30%                     | 12%                                    | 0%                  |
| Least-squares | `1e-3`        | 20                     | 18%                     | 9%                                     | 5%                  |
| Least-squares | `1e-5`        | 5                      | 31%                     | 7%                                     | -3%                 |
| Least-squares | `1e-5`        | 20                     | 19%                     | 6%                                     | 4%                  |

- **Overfitting is large even with five options.** For the least-squares algorithm, most
  of the savings disappear on other functions.
- **It grows with the number of attempts.** For the least-squares algorithm with a
  tolerance of `1e-5` and 20 training functions, the best of 20 settings seemed to save
  12 percent but saved nothing on other functions.
- **Other start points only reveal a part of it.** With five training functions, the
  least-squares algorithm still seemed to save 7 to 12 percent.

The experiment has limits. The optimizers are simple, and only options were changed. An
agent that changes code has many more possibilities to adapt to individual functions.

### Proposal: Hold out entire functions

- **A function is either used for development or for testing**, with all its start
  points, numbers of parameters and variants, and in all benchmark sets. Many of our
  problems share a function: the 54 problems in `"more_wild"` are based on 22 functions.
- **Closely related functions stay together.** For this, `BenchmarkFunction` gets the
  attribute `family`. For example, `PowellSingular` and `ExtendedPowellSingular` belong
  to one family. By default, each function is its own family.
- **Additional start points are still useful**, but for a different reason: they make
  results more precise. Validation and test should therefore use several start points.
- **Known solutions must not help.** Of our 54 functions with stored solutions, ten have
  a solution that only consists of ones or zeros, for example the Rosenbrock function.
  An agent knows this or can guess it. In a study of 90 evolutionary algorithms, 47 were
  biased towards the center of the search region, where many test functions have their
  solution ([Kudela, 2023](https://arxiv.org/abs/2301.01984)). With the new argument
  `random_shift=True`, `get_benchmark_problems` moves each problem, including its start
  point, bounds and solution. BBOB does this for the same reason. It does not replace
  new functions.

### Proposal: Three sets, of which two can be combined

| **Set**        | **Purpose**                                | **Who uses it**                  | **How often**            | **What is reported back**      |
| -------------- | ------------------------------------------ | -------------------------------- | ------------------------ | ------------------------------ |
| `"training"`   | finding and testing ideas, setting options | developer or agent               | as often as needed       | everything                     |
| `"validation"` | deciding whether a change is kept          | a script the agent cannot change | once per proposed change | only "accepted" or "rejected"  |
| `"test"`       | measuring the final improvement            | a maintainer                     | once at the end          | everything, whatever comes out |

**Two sets are enough for tuning a few options.** Training and validation functions are
then used together for tuning. In our experiment, holding back a third of these
functions to choose between the ten best settings was never better than using all of
them for training.

**Agents that change code need all three.** The result on the training set says little
after hundreds of attempts, and the test set may only be used once. Without a validation
set, nobody notices when an agent stops making real progress. The validation set is not
unbiased either, because it is used many times. It can only stop bad changes. Our
experiment did not cover this case, so the recommendation is based on the literature.

(ep04-sizes)=

### Proposal: Sizes

The number of functions matters, not the number of problems. The following table shows
how many functions a test set needs to detect a real improvement in four of five cases,
with a five percent risk of a false alarm. The ranges cover both optimizers and both
tolerances of our experiment.

| **True savings** | **One start point per function** | **Four start points per function** |
| ---------------- | -------------------------------- | ---------------------------------- |
| 10%              | 192 to 381                       | 100 to 171                         |
| 20%              | 43 to 85                         | 23 to 39                           |
| 30%              | 17 to 34                         | 9 to 15                            |
| 50%              | 5 to 9                           | 3 to 4                             |

- **Division:** 50 percent of the functions are used for training, 25 percent for
  validation and 25 percent for the test. For tuning with two sets, this means 75 and 25
  percent. In our experiment, 30 instead of 20 training functions increased the true
  savings by at most one percentage point, so we can afford to hold out half of the
  functions.
- **Start points:** at least four per function for validation and test.
- **Minimum:** 15 test functions, which can show savings of about 30 percent. The goal
  is 40, which can show savings of about 20 percent. This requires 160 functions in
  total.
- **What we have:** `"more_wild"` and `"cartis_roberts"` together contain 65 different
  functions, i.e. about 16 for the test. Each set alone is too small. The
  [new sets](#ep04-benchmark-sets) increase the number, and sets should be combined for
  development if an algorithm supports them.
- **Small improvements cannot be proven** with our sets. This has to be stated instead
  of reporting them as progress.

### Proposal: User interface

There are three options:

**Option 1: An argument of `get_benchmark_problems`.** Each function belongs to one of
the three sets. This is fixed when the function is added to optimagic.

```python
problems = om.get_benchmark_problems("more_wild", split="training", n_start_points=4)
```

- Pro: It is simple, and test problems never appear in a script for tuning.
- Pro: A function stays in the same set in all benchmark sets, for all users and in all
  later versions. A test function of today is never a training function of tomorrow.
- Con: Users cannot choose a different division.

**Option 2: A separate step**, for example
`split_benchmark_problems(problems, sizes=(0.5, 0.25, 0.25), seed=0)`.

- Pro: It works for all dictionaries of problems and with all sizes.
- Con: The division changes with the seed and whenever problems are added. Test
  functions of one project are then training functions of the next one.
- Con: It is tempting to try several seeds.

**Option 3: Separate names**, for example `"more_wild_test"`.

- Pro: No new concept is needed.
- Con: There are three times as many names, and combining sets is cumbersome.

**We propose option 1.**

- `split` can be `"training"`, `"validation"`, `"test"`, a list of them or `None`. The
  default is `None`, which returns all problems. This is correct for comparing finished
  optimizers.
- `BenchmarkFunction` gets the attribute `split`. All functions of a family have the
  same value. It is drawn randomly, separately for groups of functions with similar
  properties, such that all three sets contain easy and difficult functions with few and
  many parameters. Results of optimizers are not used for this.
- Users can set `family` and `split` for their own functions.
- The results know the family and the split of each problem.
  `results.subset(split="test")` selects them.

### Proposal: Report on improvements

A new report compares two versions of an algorithm:

```python
training_and_validation = om.get_benchmark_problems(
    "more_wild", split=["training", "validation"], n_start_points=4
)
results = om.run_benchmark(training_and_validation, {"old": old, "new": new})

om.benchmarking.improvement_report(
    results, baseline="old", candidate="new", max_cost=1_000
)
```

It has one row per split with the number of functions, the share of problems solved by
both versions, the average savings and a 95 percent confidence interval.

- **Average savings** are based on the geometric mean of the cost ratios, so that a few
  expensive problems do not dominate. First, we average over the start points of a
  function, then over functions. The cost of each problem is calculated as in
  [`cost_score`](#ep04-scalar-metrics), with the same defaults for tolerances and
  unsolved problems.
- **The confidence interval** is calculated by drawing entire families with replacement.
  Start points of the same function are not independent. Treating them as independent
  would make the interval too small.
- **Overfitting is visible** as a difference between the rows.

## New plots and reports

### `solution_cost_plot`

A colored grid with one row per optimizer and one column per problem. The color shows
the cost of solving the problem. Problems are sorted from easy to difficult. Unsolved
problems have a separate color. The plot shows which problems are difficult for which
optimizer. This is hidden in profiles.

### `accuracy_plot`

Profiles fix the accuracy and show the cost. This plot fixes the cost with `max_cost`
and shows the accuracy. The x-axis is the number of correct digits, i.e. the negative
logarithm (base 10) of the share of the improvement that is still missing. The y-axis is
the share of problems for which this accuracy was achieved. No tolerance has to be
chosen, and unsolved problems still contain information. Beiranvand, Hare and Lucet
(2017) recommend this type of plot.

It replaces `deviation_plot`, which is not part of the public interface.
`deviation_plot` averages over problems, so a few difficult ones dominate.

### `benchmark_summary`

A table with one row per optimizer: the share of solved problems for several tolerances,
the share of problems on which it was the best optimizer, the share of runs that used up
their evaluations and the number of errors.

### `comparison_plot`

Compares exactly two optimizers. There is one bar per problem that shows the logarithm
of the ratio of their costs, sorted by size. This is useful to judge a change to one
algorithm. [Shi et al. (2023)](https://arxiv.org/abs/2102.09762) use such plots for a
detailed comparison of derivative-free optimizers with optimizers that use numerical
derivatives.

(ep04-scalar-metrics)=

## Scalar metrics

A scalar metric condenses all results of an optimizer into one number. This loses
information but makes it possible to rank optimizers. Currently, there is no such
number: `rank_report` ranks optimizers separately for each problem.

There are three families of scalar metrics in the literature. We propose one function
for each of them:

|                       | **`profile_score`**                                       | **`cost_score`**                                      | **`convergence_score`**                          |
| --------------------- | --------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------ |
| **What it measures**  | how close an optimizer is to the best one on each problem | average cost of solving a problem                     | average accuracy during the entire run           |
| **Family**            | area under a profile                                      | average run time with a penalty                       | area over the convergence curve                  |
| **Unit**              | 0 to 1, higher is better                                  | same as the cost model, lower is better               | 0 to 1, higher is better                         |
| **Unsolved problems** | no points                                                 | count as twice `max_cost`                             | count with the accuracy that was reached         |
| **Main advantage**    | belongs to a well-known plot                              | easy to interpret: half the score means half the cost | needs neither a penalty nor a list of tolerances |
| **Main disadvantage** | changes if optimizers are added or removed                | the penalty is arbitrary                              | hard to interpret                                |

### Common rules

All three functions have the results as only positional argument, for example
`om.benchmarking.cost_score(results)`, and return one number per optimizer.

- **`cost_model`** works as in all plots.
- **`max_cost`** is the budget for each problem. Everything after it is ignored. As for
  `max_evaluations`, it can be a number or a function of the number of parameters. The
  default is the price of `100 * (n + 1)` function evaluations. This is a tenth of the
  default for `max_evaluations`, so runs are long enough even if an optimizer evaluates
  ten points in parallel. There is a warning if an unsolved run used up its evaluations
  before `max_cost`. With `cost_model="walltime"`, `max_cost` has to be set.
- **`y_precision`** is `(1e-1, 1e-3, 1e-5, 1e-7)` by default. `profile_score` and
  `cost_score` average over these tolerances, because the best optimizer can depend on
  the tolerance. `convergence_score` only needs the strictest one.
- **All problems and tolerances have the same weight.** With `return_data=True`, the
  functions return the values for each problem, so users can choose other weights.
- **Optimizers must have results for the same problems.** Otherwise, there is an error.
  An optimization that raised an error is judged by the evaluations before the error.

In the following code, `costs` has one column per optimizer and one row for each
combination of problem and tolerance. Costs are infinite if a problem was not solved
within `max_cost`.

### `profile_score`

An optimizer gets one point for a problem if it has the lowest cost of all optimizers.
It gets no points if it needs `max_ratio` times the lowest cost or does not solve the
problem. In between, points decrease with the logarithm of the cost: with the default
`max_ratio=20`, an optimizer that needs twice the lowest cost gets 0.77 points.

```python
def profile_score(costs, max_ratio=20):
    ratios = costs.div(costs.min(axis=1), axis=0)
    points = 1 - np.log(ratios) / np.log(max_ratio)
    return points.clip(0, 1).fillna(0).mean()
```

This is exactly the area under the performance profile with a logarithmic x-axis that
ends at `max_ratio`, divided by the length of the axis. The area does not have to be
calculated numerically.

- **Sources:** Porcelli and Toint ([2017](https://arxiv.org/abs/1711.09407)) tune an
  algorithm by maximizing such an area.
  [OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf) and the AlgoPerf
  benchmark for neural networks ([Dahl et al., 2023](https://arxiv.org/abs/2306.07179))
  use it to score optimizers.
- **Default:** Porcelli and Toint also use profiles that end at 20. In our test below,
  94 percent of all solved cases needed less than 20 times the lowest cost.

### `cost_score`

This is the geometric mean of the costs. Unsolved problems count as `penalty_factor`
times `max_cost`. The default is two.

```python
def cost_score(costs, max_cost, penalty_factor=2):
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
`accuracy_plot`, divided by the number of digits that `y_precision` requires. The score
is the average accuracy between the first evaluation and `max_cost`. If an optimizer
stops earlier, it keeps its last accuracy.

```python
def convergence_score(cost, missing, max_cost, y_precision=1e-7, fun=1.0):
    accuracy = np.log(missing.clip(y_precision, 1)) / np.log(y_precision)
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
  weight. For this reason, `cost_model="walltime"` is not supported: there is no price
  of a function evaluation at which the axis could start.

### How much do the defaults matter?

We tested the three functions with 12 optimizers on the 54 Moré-Wild problems, using the
prices of `"autodiff"`. `profile_score` and `cost_score` lead to the same order. In
`convergence_score`, only BFGS and NEWUOA switch places, with scores of 0.366 and 0.369.

This is not a coincidence. With a logarithmic axis, `convergence_score` is a rescaled
`cost_score` that averages over all tolerances and has a penalty factor of one. The
table shows by how many places an optimizer moves at most if one default is changed:

| **Change**                                                        | **`profile_score`** | **`cost_score`** | **`convergence_score`** |
| ----------------------------------------------------------------- | ------------------- | ---------------- | ----------------------- |
| `max_cost` for 20 to 200 instead of 100 times `n + 1` evaluations | 1                   | 1                | 2                       |
| only one of the four tolerances                                   | 2                   | 2                |                         |
| `y_precision` between `1e-4` and `1e-10`                          |                     |                  | 2                       |
| `max_ratio` between 10 and 100                                    | 1                   |                  |                         |
| `max_ratio=2`                                                     | 5                   |                  |                         |
| `penalty_factor` between 1 and 10                                 |                     | 1                |                         |
| arithmetic instead of geometric mean                              |                     | 4                |                         |

The defaults are therefore not critical when different optimizers are compared, as long
as costs are compared on a logarithmic scale and there are several tolerances. We did
not test how well the scores detect small changes to one algorithm.

### Existing implementations

The licenses of the following projects would allow us to copy code. We don't recommend
it, because each score only needs a few lines once `get_solution_costs` and
`get_benchmark_data` exist. We read the code but did not run it.

- **[OptiProfiler](https://github.com/optiprofiler/optiprofiler)** (BSD, 3 clauses)
  calculates areas exactly and has tests for this. We adopt the idea to average over
  tolerances. We don't adopt two defaults: the profile ends shortly after the last jump
  of any optimizer, and scores are divided by the best score. Both make scores depend
  even more on the other optimizers.
- **[IOHinspector](https://github.com/IOHprofiler/IOHinspector)** (BSD, 3 clauses) has
  the best implementation of the area over the convergence curve that we found. It is
  exact, supports linear and logarithmic axes and has a clear rule for runs that stop
  early, which we adopt. Its code is written for polars and its own data format. We
  suggest using it to calculate reference values for our tests.
- **[AlgoPerf](https://github.com/mlcommons/algorithmic-efficiency)** (Apache 2.0)
  approximates the area with 100 points and is tied to its own set of problems.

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
results.save("first_run.pkl")

om.profile_plot(results)
om.profile_plot(results, cost_model="numerical", max_cost=500)
```

### Budgets

**Current situation:** All optimizers get 1,000 evaluations, no matter how many
parameters a problem has.

**Proposal**

- `max_criterion_evaluations` is renamed to `max_evaluations`. It can be a number or a
  function of the number of parameters. The default is `1000 * (n + 1)`.
- This is only a safety limit. The interesting budget is set when plotting, with the
  argument `max_cost`. It is measured in units of the cost model. By default, everything
  is shown.

A budget in units of numerical gradients would not be a better default for `max_cost`:
the number of parameters is not the only thing that makes a problem difficult.

(ep04-convergence)=

### Turning off convergence criteria

We keep `disable_convergence=True` as default. If an optimizer stops early, we do not
know what it could have achieved. Moré and Wild (2009) and
[Beiranvand, Hare and Lucet (2017)](https://arxiv.org/abs/1709.08242) do the same or
recommend it.

**Current situation:** Only the options `convergence_ftol_rel`, `convergence_xtol_rel`
and `convergence_gtol_rel` are changed. All others stay active.

**Proposal:** The options are found by their names, as defined in
[EP-03](#eepalignment). There is no list or method per algorithm.

- All options with the names `convergence_ftol_*`, `convergence_xtol_*` and
  `convergence_gtol_*` are set to the smallest value that is allowed. This follows from
  the type of the option: 0 for a `NonNegativeFloat` and a tiny number for a
  `PositiveFloat`.
- Options that count iterations without improvement, such as
  `convergence_iter_noimprove`, are set to `max_evaluations`.
- Options that were set by the user are not changed.

This only works if options have correct names. In SciPy's Powell algorithm, for example,
`convergence_xtol_rel` is the precision of the line searches. If it is very small, the
algorithm solves 34 instead of 39 problems. The option gets a different name and is then
left alone. All such cases are part of the
[list of algorithms to fix](ep-04-plan/algorithms-to-fix.md).

### Several runs for random algorithms

**Current situation:** Each optimizer runs once per problem, even if its result depends
on random numbers.

**Proposal:** `run_benchmark` gets the arguments `n_repetitions` and `seed`.

- All algorithms with the option `seed` are repeated. These are 55 of 92 algorithms.
  Others run once.
- Each repetition gets its own seed. It is calculated from `seed`, the names of the
  problem and the optimizer and the number of the repetition. Adding an optimizer or a
  problem therefore does not change the other results.
- In profiles, each of ten repetitions counts as a tenth of a problem. If an optimizer
  solves a problem in seven of ten runs, this adds 0.7 solved problems. Beiranvand, Hare
  and Lucet (2017) recommend a similar approach.
- If a user sets the seed of an algorithm, it runs only once.

### Errors

- If an optimizer raises an error, the evaluations before the error are kept in an
  unfinished `OptimizeResult`.
- An algorithm that does not collect a history leads to an entry in the
  `traceback_report`. Currently, it stops the whole benchmark.
- `OptimizeOptions` gets the field `error_handling`. It is needed for problems that
  cannot be evaluated everywhere.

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

    def save(self, path: str | Path) -> None: ...

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResults: ...
```

- **`merge`** raises an error if two different problems have the same name or if the
  same key occurs twice. Users can rename optimizers first, for example to compare two
  versions of the same algorithm.
- **Plots and reports** get the results as only positional argument, e.g.
  `om.profile_plot(results)`.

`BenchmarkProblemInfo` contains what is needed to judge results, but not the functions:

```python
@dataclass(frozen=True)
class BenchmarkProblemInfo:
    n_params: int
    start_params: NDArray[np.float64]
    start_fun: float
    solution: BenchmarkSolution | None
    tags: frozenset[str]
    family: str
    split: Literal["training", "validation", "test"] | None
    noise: BenchmarkNoise | None
    scaler: BenchmarkScaler | None
    undefined_regions: BenchmarkUndefinedRegions | None
    plateaus: BenchmarkPlateaus | None
```

A single result looks as follows:

```python
@dataclass(frozen=True)
class BenchmarkResult:
    optimize_result: OptimizeResult

    noise_free_fun: NDArray[np.float64]
    """Function value without noise, one entry per evaluation."""

    params_distance: NDArray[np.float64] | None
    """Distance to the known solution, one entry per evaluation."""

    constraint_violation: NDArray[np.float64] | None
    """Violation of the constraints, one entry per evaluation."""

    end: Literal["stopped", "budget", "error"]
    """Whether the optimizer stopped by itself, reached the maximum number of
    evaluations or raised an error."""

    run_info: BenchmarkRunInfo
    traceback: str | None = None


@dataclass(frozen=True)
class BenchmarkRunInfo:
    run_id: str
    date: datetime
    max_evaluations: int
    disable_convergence: bool
    seed: int | None
    optimagic_version: str

    optimizer_package: str
    """The package that contains the optimizer, for example "scipy"."""

    optimizer_package_version: str

    implementation: Literal["python", "rust"]
    """Whether the benchmark function ran in Python or Rust."""
```

The arrays with one entry per evaluation are calculated directly after the optimization,
while the benchmark function is still available. If results with different `run_id` are
compared by wall time or with recorded overhead, there is a warning.

The separate fields for the histories of parameters, times and batches are removed. They
are part of `optimize_result.history`.

**Size:** Parameters need most of the space. A run with 100 parameters and 100,000
evaluations needs about 80 megabytes. By default, `run_benchmark` therefore only keeps
the distance to the solution and removes the parameters from the history. They are kept
with `store_params=True`.

### File formats

`save` and `load` support two formats. The format is determined by the file extension.

|                    | **Pickle (`.pkl`)**                             | **Stable format (`.zip`)**                       |
| ------------------ | ----------------------------------------------- | ------------------------------------------------ |
| **Content**        | the complete object                             | everything that is needed for plots and reports  |
| **Implementation** | pickle file with the version of optimagic       | JSON for descriptions, NumPy files for histories |
| **Readable by**    | the same or a similar version of optimagic      | all later versions and other languages           |
| **Use case**       | everyday work, looking at a single optimization | publications, long-term comparisons              |

- If a pickle file cannot be loaded, the error message contains the version of optimagic
  with which it was created. As with all pickle files, users should only open files they
  trust.
- The stable format has its own version number. It has no new dependencies. The field
  `algorithm_output` and other objects that only one algorithm knows are not saved.

## Judging results

All plots and reports get their data from the same two internal functions:

1. `get_benchmark_data` returns a table with one row per evaluation. It contains the
   problem, optimizer, repetition, cost and the share of the possible improvement that
   is still missing.
1. `get_solution_costs` returns the cost of solving each problem for one or several
   tolerances. It is infinite if a problem was not solved.

Every plot gets the argument `return_data=False`. If it is `True`, the function returns
the table behind the plot. In tranquilo-dev, this data had to be extracted from the
figure.

### What counts as the best value

We compare to the known solution whenever possible. If it is not known, or only the best
value found so far is known, we use the best value in the results if it is lower. Moré
and Wild (2009) always use the best value that was found.

With our rule, the results of an optimizer do not depend on the other optimizers. The
disadvantage is that some problems may be solved by no optimizer. This has to be
visible: `profile_plot` shows a horizontal line for the share of problems that were
solved by at least one optimizer.

### Tolerances

- `y_precision` keeps its default of `1e-4`.
- `x_precision` changes from `1e-4` to `1e-2`. Near a minimum, an error in the function
  value is roughly proportional to the square of the error in the parameters. In our
  runs, the median error in the parameters was 0.011 when the function value had a
  precision of `1e-4`.
- Integers are accepted, and `None` means that lines are not cut.

### Judging by parameters

This only makes sense if the solution is unique and the function value clearly reacts to
the parameters. It applies to only 26 of 53 Moré-Wild problems. On these, judging by
parameters and by function value agreed in 96 percent of the runs.

`BenchmarkSolution` gets the field `identified: bool | None`. Only problems where it is
`True` are used if results are judged by parameters. The plot shows how many problems
were left out.

### Constraints

A point that violates the constraints can have a better function value than the
solution. For example, COBYLA evaluated a point with a value of 1.61 although the
constrained minimum is 2.0. Today, this counts as solved.

Evaluations that violate a constraint by more than `constraint_tolerance` are ignored
when we judge results. They still count as cost. The default is `1e-6`.

### Smaller corrections

- Counting starts at one. Today, a problem that is solved with the fourth evaluation has
  a cost of three.
- An undefined function value (`NaN`) counts as no improvement. Today, it erases the
  rest of the curve.
- `profile_plot` works if no problem was solved. Today, there is an `IndexError`.

## Existing plots

(ep04-profile-plot)=

### `profile_plot`

```python
om.profile_plot(
    results,
    cost_model="autodiff",
    y_precision=[1e-1, 1e-3, 1e-5, 1e-7],
    max_cost=1_000,
)
```

- **Several tolerances** lead to one panel each. The ranking of optimizers can depend on
  the tolerance: with a budget of 1,000 evaluations, Nelder-Mead solved almost all
  problems at `1e-1` but only 54 percent at `1e-7`.
- **Exhausted budgets are marked.** A line is solid as long as all problems were either
  solved or given up by the optimizer. It is dashed as soon as one unsolved problem had
  used up its evaluations. From there on, the true share could be higher. This is
  necessary because the same number of evaluations can lead to different costs. An
  optimizer with cheap derivatives can end much earlier on the x-axis than others.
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

### Options for data profiles

Today, we cannot draw the data profiles of Moré and Wild (2009). There are three
options. This proposal does not decide between them.

**Option 1: No data profiles.** The documentation explains that a profile that is not
normalized answers the same question: How many problems are solved with a given budget?

- Pro: There is nothing to implement, and there is one concept less to learn.
- Pro: The costs of derivatives are covered by cost models, which data profiles ignore.
- Con: Problems with many parameters need more evaluations and dominate the right side
  of the plot. This is why Moré and Wild normalize. With small sets of similar problems,
  it matters less.
- Con: Readers of the literature miss a well-known plot.

**Option 2: A predefined cost model.** Costs are divided by the cost of `n + 1` function
evaluations, for example with `cost_model="gradient_estimates"`.

- Pro: It is a small addition that works in all plots.
- Con: It mixes prices with normalization. It cannot be combined with other prices, for
  example those for numerical derivatives.
- Con: It is hard to find for users who look for a data profile.

**Option 3: An argument of `profile_plot`.** The argument `profile_type` replaces
`normalize_runtime` and can be `"absolute"`, `"performance"` or `"data"`.

- Pro: The names are those from the literature, and it works with every cost model.
- Con: Users have to understand three types of profiles, and two of them answer nearly
  the same question.
- Con: Data profiles have no clear meaning if costs are measured in seconds.

### `convergence_plot`

- The y-axis stays linear, with `y_scale="log"` as option. On a linear axis, lines
  cannot be distinguished as soon as 99 percent of the improvement is achieved.
- A marker at the end of each line shows whether the optimizer stopped, solved the
  problem, used up its evaluations or raised an error.
- If there are several repetitions, there is one thin line per repetition.

### Reports

`convergence_report`, `rank_report` and `traceback_report` use the new functions for
judging results. Otherwise, they stay as they are.

### All plots

- An optimizer has the same color in all plots of the same results.
- `palette` also accepts a dictionary that maps optimizers to colors.
- `profile_plot` gets the arguments `algorithm_subset` and `problem_subset`, which
  `convergence_plot` already has.

(ep04-documentation)=

## Documentation

### Current situation

There is one how-to guide. It shows how to call the functions but gives little advice:

- It does not explain how to choose problems, how many are needed or which plot answers
  which question.
- It does not mention typical mistakes, for example comparing numerical with closed form
  derivatives without counting their costs.
- There is nothing on using benchmarks to develop or tune algorithms. Overfitting is not
  mentioned.
- The benchmark sets are not described.
- Agents get no guidance. They find the functions but not the rules for using them.

This is a problem because benchmarks are easy to run and easy to misuse. A wrong
benchmark does not raise an error. It produces a plot that looks convincing.

### Proposal: One place for each type of information

| **Document**                                      | **Question it answers**                         | **Status**     |
| ------------------------------------------------- | ----------------------------------------------- | -------------- |
| How-to guide "How to compare optimizers"          | Which optimizer is best for my type of problem? | rewrite        |
| How-to guide "How to develop and tune algorithms" | Is my change a real improvement?                | new            |
| Explanation "Background on benchmarking"          | Why do we do it this way?                       | new            |
| Reference "Benchmark sets"                        | What is in a set, and what is it good for?      | new, generated |
| Docstrings                                        | What does this function or argument do?         | extend         |
| [Skill](#ep04-skill) for agents                   | What do I have to do, in which order?           | new            |

- **The how-to guides** each follow one complete example, from the question to a short
  written conclusion. Best practices are explained at the step where they matter and
  repeated as a checklist at the end.
- **The background page** explains performance profiles, cost models, tolerances and
  overfitting, with the literature and the experiments from this proposal. The guides
  link to it and stay short.
- **The list of benchmark sets** is created from the code when the documentation is
  built. For each set, it shows the purpose, the source and the suitable optimizers. For
  each function, it shows the family, the split, the numbers of parameters for which it
  is used and the tags. It therefore cannot become outdated.

### Best practices for comparing optimizers

The first guide covers the following points. Most of them follow the recommendations of
Beiranvand, Hare and Lucet (2017) and
[Bartz-Beielstein et al. (2020)](https://arxiv.org/abs/2007.03488).

**Before running anything**

- **Start with a question**, for example "Which optimizer should I use for a likelihood
  function with 20 parameters and closed form derivatives?". It determines the problems,
  the cost model and the plot.
- **Choose problems that are similar to your own.** Do not mix problems of very
  different sizes or types and then look at one average. If you have a fast version of
  your own problem, add it.
- **Use enough problems.** Beiranvand, Hare and Lucet recommend at least 20. With fewer
  problems, the result is an example and not a benchmark.
- **Compare what can be compared.** Give all optimizers the same start points and the
  same information. Either tune all optimizers or none. Remember that default options
  differ, for example for the first step size.

**Running**

- **Start small**, with few problems and a low limit on evaluations. Look at the
  `traceback_report` before you start a long run.
- **Leave convergence criteria turned off**, unless the question is when optimizers
  stop.
- **Use several repetitions for random algorithms.**
- **Save the results**, and merge them with later runs instead of running everything
  again.

**Interpreting and reporting**

- **Choose the cost model that fits your application.** Check whether the conclusion
  changes with other prices. If it does, report that.
- **Consider the overhead of the optimizers.** By default, it is ignored. If your
  function takes less than about a second, repeat the plot with recorded overhead and
  the duration of your function. If you publish results about a new optimizer, always
  show both.
- **Look at more than one plot and tolerance.** The guide has a table that maps
  questions to plots:

| **Question**                                   | **Plot or report**                                                    |
| ---------------------------------------------- | --------------------------------------------------------------------- |
| Which optimizer solves most problems?          | `profile_plot` with several tolerances                                |
| How accurate is the solution after my budget?  | `accuracy_plot`                                                       |
| Which problems are difficult for an optimizer? | `solution_cost_plot`                                                  |
| What happens on one problem?                   | `convergence_plot`                                                    |
| Which of two optimizers is better, and where?  | `comparison_plot`                                                     |
| Is the new version of an algorithm better?     | `improvement_report`                                                  |
| Did something go wrong?                        | `traceback_report`, share of exhausted budgets in `benchmark_summary` |

- **Read the plots correctly.** This covers solid, dashed and horizontal lines, and that
  performance profiles only identify the best optimizer. For a comparison of two
  optimizers, `comparison_plot` is better.
- **Report what others need to repeat the benchmark:** question, problems, optimizers
  with their options, how the options were chosen, cost model, limits, repetitions,
  seeds and versions. Most of this is stored in the results.
- **Report failures and limits.** This includes problems that an otherwise good
  optimizer cannot solve.

The guide also explains for which purposes other projects are a better choice.

(ep04-development-guide)=

### Best practices for developing algorithms

The second guide is written for people who develop or tune algorithms, with or without
agents. Overfitting is its main topic. The division of the functions and the sizes are
defined in the section on [overfitting](#ep04-overfitting). The guide explains them with
one example and adds the following advice. Additional rules for agents are
[below](#ep04-agent-rules).

**Overfitting is more than tuning options**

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

**Before the first change**

1. **Write down the goal**: the type of problem, benchmark sets, tolerances, cost model,
   `max_cost` and the smallest improvement that would be worth the additional code.
1. **Check that the improvement can be detected** with the available number of
   functions. Beiranvand, Hare and Lucet recommend 100 or more problems for comparing
   two versions of the same algorithm. Our [table of sizes](#ep04-sizes) is more precise
   because it distinguishes functions from start points.
1. **Freeze the old version** as baseline and save its results. Always compare to this
   version and not only to the previous attempt. Otherwise, many small changes that are
   just noise look like progress.
1. **Make sure that the algorithm is correct.** Errors in an implementation often only
   make an algorithm slower. Unit tests of single steps find them, profiles don't.

**While developing**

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

**At the end**

1. **Simplify.** Remove each new part once and check on the training set whether the
   result gets worse. If not, the part is deleted.
1. **Use the test set once** and report the result for all three sets.
1. **Compare to the best alternatives**, not only to the old version. Tune them with the
   same effort or state that this was not done.
1. **Describe where the new version is worse.**
1. **Save the results and the script** with the pull request, so that the next change
   can be compared to them.

**Signs of overfitting**

The guide ends with a list of warning signs. One of them is enough to stop and check:

- The improvement is much larger for training than for validation.
- Most of the improvement comes from one or two functions.
- It disappears with a slightly different tolerance, budget, option value or seed.
- It disappears if problems are shifted.
- There were many attempts since the last accepted change.
- Nobody can explain in two sentences why the change helps.

The numbers of 20 percent and two functions are rules of thumb. They are checked when we
[repeat our experiment](ep-04-plan/pr-29-guide-on-developing-algorithms.md) with real
algorithms.

(ep04-agent-rules)=

### Rules for development by agents

The guide also recommends rules for agents that develop algorithms. They are part of the
[skill for agents](#ep04-skill) as well. optimagic provides the sets and the report. The
program that runs an agent is not part of this proposal.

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
   probably overfitted. In the study of Bertran, Roth and Wu, a similar check found all
   38 cases of overfitting and raised six false alarms in 64 other cases.

**The test set is not secret.** It is part of a public package, and language models know
many of the functions. optimagic cannot prevent that an agent looks at them. The rules
have to be enforced by the environment in which the agent runs. Existing algorithms were
also developed with functions from `"more_wild"` and `"cartis_roberts"`. The test set
therefore only measures overfitting of changes that are made from now on.

**Important claims need a stronger test.** For a new default algorithm or a publication,
new problems are drawn at random from the CUTEst problems in S2MPJ that are not part of
optimagic. This is done after the algorithm is finished. The solution does not have to
be known, because we can compare to the best value that was found. A script for this is
placed in `.tools`. S2MPJ is not a dependency of optimagic.

(ep04-skill)=

### Skill for agents

A skill is a folder with a file `SKILL.md`. Agents always see its short description and
read the rest when a task matches. The [format](https://agentskills.io/specification) is
used by many agents. A draft of the skill is in
[a separate document](ep-04-plan/skill-draft.md).

**Why the guides are not enough:** Agents may start without searching for a guide. The
guides are also long, because they teach concepts and show plots. An agent needs the
steps, the rules it would otherwise break and a way to check that it is done.

**Content**

- **`SKILL.md`** contains the steps of every benchmark, from the question to the report.
  Each step says when it is finished.
- **`references/algorithm-development.md`** contains the rules against overfitting. It
  has to be read before an algorithm is changed or tuned. It is a separate file because
  it is not needed for comparing existing optimizers.
- **Links to the documentation** for explanations and details. We already publish each
  page as Markdown, which is easy to read for agents.

**What is repeated and what is linked:** Rules that lead to wrong results if they are
ignored are part of the skill, because agents may not follow a link or have no internet
access. Explanations, examples and lists of functions or arguments are only linked. The
guides are the authoritative source. If a rule changes, both are changed in the same
pull request.

**Special advice for agents**

- **Read numbers, not images.** All plots return their data with `return_data=True`.
- **Estimate the duration first.** Run a small version, extrapolate and ask before
  starting something that takes longer than 30 minutes.
- **Report before acting on surprising results.** Large improvements are more often
  errors than breakthroughs.
- **Do not change the rules of the game.** Problems, tolerances and budgets stay as they
  were written down, unless the user agrees to change them.
- **Separate facts from interpretation** in the final report.

**A skill is advice and not protection.** An agent can ignore it. For automatic
development, the [rules](#ep04-agent-rules) still have to be enforced by the environment
in which the agent runs.

**One or two skills?** We propose one skill for comparing optimizers and developing
algorithms, because most steps are the same. The disadvantage is that an agent has to
open a second file to see the rules against overfitting. If tests show that agents skip
it, we create two skills.

**Where is the skill stored?**

- **Option 1: Only in the repository.** It is easy to maintain but only reaches
  contributors.
- **Option 2: In a separate repository or marketplace.** Users can install it, but it
  can differ from the installed version of optimagic.
- **Option 3: In the package**, as
  `src/optimagic/.agents/skills/optimagic-benchmarking/`.
  [Shiny](https://shiny.posit.co/py/get-started/agent-skills.html) and
  [Docling](https://docling-project.github.io/docling/usage/agent_skills/) do this.
  Users run [`uvx library-skills`](https://library-skills.io/) in their project, which
  creates links to the skills of all installed packages. For Claude Code, they add
  `--claude`.

**We propose option 3.** The skill always fits the installed version, and there is only
one copy. In the repository, one line in `AGENTS.md` points to it. The folder has to be
added to `artifacts` in the build settings of `pyproject.toml`. We tried this: without
the setting, the folder is missing in the package.

**How do we know that it works?**

- Automatic tests run all code examples of the skill on a small set and check that the
  package contains the skill.
- Before the skill is merged and after larger changes, an agent does the same tasks with
  and without it. The tasks contain typical traps, for example an optimizer that only
  looks good because its derivatives are not counted, or a request to tune an option on
  `"more_wild"` and report the improvement. Advice that makes no difference is removed.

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
- An evaluation that raised an error is marked as failed.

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
  constraints, and the documentation says so. Only `"walltime"` contains it. Prices need
  decisions that we don't want to make now: Is a constraint priced relative to the
  function? Is it a by-product of the function, as in many simulations? Does each
  evaluation get its own entry in the history? They are also not urgent, because only
  ten of our algorithms support nonlinear constraints and there is no benchmark set for
  them yet.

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

### Fixes in algorithms

`run_benchmark` relies on algorithms that respect their stopping criteria, can turn off
their convergence criteria and collect a history. Several algorithms don't. They are
listed in [a separate document](ep-04-plan/algorithms-to-fix.md), together with what has
to be changed.

`run_benchmark` never stops an optimizer from outside. This would hide errors that also
affect users of `minimize`. It is a decision against the idea in
[#625](https://github.com/optimagic-dev/optimagic/issues/625), where optimagic enforces
`stopping_maxfun` for all algorithms. The issue is closed when the algorithms are fixed.

These fixes are more urgent with this proposal, because the limits become larger. For
example, the bee colony algorithm would do 80 times as many evaluations as intended.

(ep04-parallel)=

### Fast parallel evaluations

**Problem:** The complete history is sent to the worker processes with every parallel
batch. For a trivial function with 10 parameters, a batch of eight evaluations takes 11
milliseconds at the start, 0.5 seconds after 10,000 evaluations and 2.5 seconds after
50,000. This distorts the wall time of parallel optimizers, and long runs with the new
default budget would take very long.

**Proposal:** Workers only receive what they need to evaluate the function.

(ep04-current-problems)=

## Problems of the current implementation

The numbers in this section come from our own runs, mostly with the 54 Moré-Wild
problems.

**Some comparisons are wrong**

- Numerical derivatives look almost free. A numerical gradient is one entry in the
  history, no matter how many function evaluations it needed. For a problem with ten
  parameters, L-BFGS-B called the function 89 times but the history had 8 entries. As
  counted today, L-BFGS-B with numerical derivatives is faster than NEWUOA on 91 percent
  of the problems. If all function calls are counted, it is faster on 44 percent.
- Wall time is wrong. We store the time on the clock of the computer instead of the time
  since the start of the optimization. With one core, the optimizer that runs first
  always wins.
- The limit on the number of evaluations is not respected. With a limit of 300
  evaluations, 23 of 77 algorithms exceeded it by more than 10 percent. One used 24,040.
- Convergence criteria are only partly turned off. L-BFGS-B still stopped because of its
  absolute gradient tolerance in 47 of 54 problems.

**Results cannot be reused**

- There is no way to save results. Projects such as
  [tranquilo-dev](https://github.com/OpenSourceEconomics/tranquilo-dev) had to write
  their own code for storing and merging results and for redrawing our plots.
- The default limit of 1,000 evaluations is too small for larger problems. For most
  Cartis-Roberts problems, it is only enough for about ten numerical gradients. Results
  can't be extended afterwards.

**Many optimizers cannot be compared at all**

- All problems are least-squares problems, and none has bounds or constraints. More than
  half of our algorithms are global optimizers and 39 of them need bounds. They cannot
  run on any of our sets.
- There are no problems with undefined regions, jumps or parameters that hardly
  influence the function value, although these are typical concerns of our users.

**Some questions cannot be answered**

- Which problems are difficult for which optimizers?
- How accurate is the solution after a fixed budget?
- Did a change to one algorithm make it better?
- Is it also better on problems that were not used while developing it?

**Users get little advice**

- The documentation shows how to call the functions but not how to do a good benchmark.
  There is nothing on developing or tuning algorithms, and nothing for agents.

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
[preliminary work](#ep04-histories). Benchmark functions can therefore stay simple: they
only calculate values and derivatives. OptiProfiler, for example, only passes a scalar
function to the optimizers. It cannot compare least-squares, likelihood and scalar
optimizers fairly or take the costs of derivatives into account.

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
| Performance and data profiles                       | runtime profiles, which are similar | yes, for several tolerances     | not found                       |
| New plots without running again                     | yes                                 | yes                             | yes                             |
| Merging results of several runs                     | several optimizers in one report    | not found                       | yes                             |
| Training, validation and test functions             | not found                           | not found                       | only for data, not for problems |

"Not found" means that we did not find it, not that it is impossible.

**Some parts of this proposal exist elsewhere.** OptiProfiler has profiles for several
tolerances and many ways to make problems more difficult. We use the other projects as a
source of ideas and to check our results. For someone who only wants to compare
derivative-free optimizers for scalar functions, OptiProfiler is a good choice today.
The how-to guide mentions this.

### Rewriting problems instead of using other packages

We rewrite the selected problems from CUTEst and BBOB instead of loading them from S2MPJ
or COCO. The reasons are:

- **Rust:** We implement all functions in [Rust](#ep04-rust), because speed is important
  for large benchmarks. For this, we need our own, readable versions as starting point
  and reference.
- **Structure:** Our functions return residuals or likelihood contributions and provide
  the derivatives that each type of optimizer needs.
- **Information:** We have to store start regions for each problem, and families and
  splits for each function.
- **No dependencies:** Results do not change because another package changed.
- **Correct definitions:** We test each function against the original. The developers of
  OptiProfiler
  [found ten problems](https://www.optprof.com/latest/user/problem_libraries/s2mpj.html)
  in S2MPJ that differ from the CUTEst problems with the same names.

The disadvantage is the effort. We therefore only rewrite problems that make a set
clearly better and do not try to cover complete collections.

### Licenses

The licenses allow this. optimagic has an MIT license.

| **Source**                                           | **License**                           | **What we use**                                 |
| ---------------------------------------------------- | ------------------------------------- | ----------------------------------------------- |
| [CUTEst problem files](https://github.com/ralna/SIF) | BSD, 3 clauses                        | definitions of problems                         |
| [S2MPJ](https://github.com/GrattonToint/S2MPJ)       | BSD, 3 clauses                        | values for tests                                |
| [COCO](https://github.com/numbbo/coco)               | BSD, 3 clauses, with a few exceptions | definitions of BBOB functions, values for tests |
| [BenDFO](https://github.com/POptUS/BenDFO)           | BSD, 3 clauses                        | definitions of the Moré-Wild problems           |
| [PyCUTEst](https://github.com/jfowkes/pycutest)      | GPL, version 3                        | nothing                                         |

- **Attribution:** A rewritten function can count as a modified version of the original.
  The BSD license then requires that we include the copyright notice and the text of the
  license. We add a file with the notices of CUTEst, COCO and BenDFO to the repository
  and to the packages. The existing sets need this as well. The documentation of each
  function names its source.
- **Exceptions in COCO:** Some files have an LGPL or GPL license, for example a data
  structure for problems with several objectives. We don't need any of them.
- **PyCUTEst:** Its code must not be copied into optimagic, because the GPL is not
  compatible with distributing it under our license.
- **Other sources:** If the definition of a problem is taken from elsewhere, for example
  because it contains a data set, its license is checked and stated in the list of
  problems before the function is implemented. If the license is unclear, the problem is
  replaced by another one.

(ep04-compatibility)=

## Breaking changes and deprecations

[#743](https://github.com/optimagic-dev/optimagic/pull/743) adds a policy for
deprecations to the contributor guide. For this proposal and [EP-05](#eeplogging), we
apply it as follows:

- **Arguments and options get a deprecation period.** If one is renamed or removed, the
  old one still works in version `0.6.0` and shows a `FutureWarning` that contains the
  new code. It is removed in version `0.7.0`.
- **We break compatibility directly** if the old behavior gives misleading results, or
  if we would have to keep a lot of old code or a dependency. The most important example
  is the new logger, which allows us to remove `sqlalchemy` right away.

### Deprecations

| **Before**                                                    | **After**               | **Until version `0.7.0`**                                        |
| ------------------------------------------------------------- | ----------------------- | ---------------------------------------------------------------- |
| `runtime_measure` in plots and reports                        | `cost_model`            | translated, see below                                            |
| `problems` as first argument of benchmark plots and reports   | only `results`          | accepted and ignored, because `results` contains the information |
| `max_criterion_evaluations` in `run_benchmark`                | `max_evaluations`       | same meaning                                                     |
| [some options of algorithms](ep-04-plan/algorithms-to-fix.md) | names that follow EP-03 | old names work                                                   |
| `disable_history` in `mark.minimizer`                         | removed                 | accepted and ignored                                             |
| benchmark set `"estimagic"`                                   | combine other sets      | still available                                                  |

The values of `runtime_measure` are translated such that the plots stay the same:

- `"n_batches"` becomes a cost model in which all prices are one. Ten evaluations that
  were submitted by an optimizer with a batch size of four cost three, as today.
- `"n_evaluations"` becomes the same cost model, but all evaluations are counted one
  after the other. Today, every entry of the history counts as one evaluation, also if
  only a derivative was evaluated.
- `"walltime"` becomes `cost_model="walltime"`.

If both arguments are used, there is an error.

### Breaking changes

All of these changes are made before version `0.6.0`.

| **Change**                                                                                        | **Why there is no deprecation period**             |
| ------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Without `cost_model` or `runtime_measure`, all plots and reports include the costs of derivatives | the old numbers are misleading; there is a warning |
| In the same case, evaluations that were done in parallel are counted as parallel                  | same reason                                        |
| `run_benchmark` returns `BenchmarkResults`; keys have an additional entry for the repetition      | we would have to keep two formats of results       |
| The history fields of `BenchmarkResult` are removed                                               | same reason                                        |
| Plots and reports don't accept results from earlier versions                                      | same reason                                        |
| The default number of evaluations in `run_benchmark` depends on the number of parameters          | the old default is too small for larger problems   |
| `disable_convergence=True` turns off all convergence criteria                                     | the old behavior is an error                       |
| The default of `x_precision` is `1e-2`                                                            | the old default is too strict                      |
| `run_benchmark` evaluates the points of a batch one after the other                               | starting workers takes longer than the evaluations |
| `optimagic.timing.CostModel` and the predefined cost models in this module are replaced           | they are not used and not documented               |

The warning is only shown if derivatives were used or if evaluations were done in
parallel. It says what changed and how to get the old numbers.

## Open questions

1. **Which option do we choose for data profiles?** See [above](#ep04-data-profiles).
1. **Is the default for `max_evaluations` feasible for large problems?** With 100
   parameters, it allows about 100,000 evaluations. For the 60 Cartis-Roberts problems,
   these are up to 6 million evaluations per optimizer.
1. **Should the parameters be removed from the history by default?** The alternative is
   to keep them and accept large files.
1. **What is the default for `n_repetitions`?** The proposal is one, so that quick
   benchmarks stay quick. Results for random algorithms are then not reliable.
1. **Should all algorithms be repeated on noisy problems?** Then even the result of a
   deterministic algorithm depends on random numbers.
1. **Which point do we judge for noisy problems?** An optimizer can evaluate a very good
   point without noticing it. The alternative to judging all evaluated points is to
   judge only the returned one.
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
   documentation and to add new test functions regularly.

(ep04-plan)=

## Implementation

The work is divided into 33 pull requests. Each of them can be done by one person or
agent, and can be reviewed and merged on its own. They are described in a
[separate plan](ep-04-plan/plan.md), with one document per pull request.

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
- Cenikj, Petelin, Seiler, Cenikj and Eftimov (2025),
  [Landscape Features in Single-Objective Continuous Optimization: Have We Hit a Wall in Algorithm Selection Generalization?](https://arxiv.org/abs/2501.17663)
- Dahl, Schneider, Nado, Agarwal et al. (2023),
  [Benchmarking Neural Network Training Algorithms](https://arxiv.org/abs/2306.07179)
- De Nobel, Ye, Vermetten, Wang, Doerr and Bäck (2024),
  [IOHexperimenter: Benchmarking Platform for Iterative Optimization Heuristics](https://arxiv.org/abs/2111.04077)
- Dolan and Moré (2002),
  [Benchmarking optimization software with performance profiles](https://arxiv.org/abs/cs/0102001)
- Dwork, Feldman, Hardt, Pitassi, Reingold and Roth (2015),
  [Generalization in Adaptive Data Analysis and Holdout Reuse](https://arxiv.org/abs/1506.02629)
- Eggensperger, Lindauer and Hutter (2019),
  [Pitfalls and Best Practices in Algorithm Configuration](https://arxiv.org/abs/1705.06058)
- Gould and Scott (2016),
  [A note on performance profiles for benchmarking software](https://centaur.reading.ac.uk/74694/1/perform_toms.pdf)
- Graham, Leyton-Brown and Roughgarden (2023),
  [Formalizing Preferences Over Runtime Distributions](https://arxiv.org/abs/2205.13028)
- Gratton and Toint (2024),
  [S2MPJ and CUTEst optimization problems for Matlab, Python and Julia](https://arxiv.org/abs/2407.07812)
- Hansen, Auger, Brockhoff, Tušar and Tušar (2016),
  [COCO: Performance Assessment](https://arxiv.org/abs/1605.03560)
- Huang, Ragonneau and Zhang (2026),
  [OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf)
- Hutter, Hoos, Leyton-Brown and Stützle (2009),
  [ParamILS: An Automatic Algorithm Configuration Framework](https://arxiv.org/abs/1401.3492)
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
- Nikolikj, Doerr and Eftimov (2023),
  [RF+clust for Leave-One-Problem-Out Performance Prediction](https://arxiv.org/abs/2301.09524)
- Porcelli and Toint (2017),
  [A note on using performance and data profiles for training algorithms](https://arxiv.org/abs/1711.09407)
- Shi, Xuan, Oztoprak and Nocedal (2023),
  [On the numerical performance of derivative-free optimization methods based on finite-difference approximations](https://arxiv.org/abs/2102.09762)
- Van Stein and Bäck (2024),
  [LLaMEA: A Large Language Model Evolutionary Algorithm for Automatically Generating Metaheuristics](https://arxiv.org/abs/2405.20132)
- [SOLAR](https://arxiv.org/abs/2406.00140), a collection of simulation-based benchmark
  problems
