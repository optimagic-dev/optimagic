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

- **Cost models** state how expensive a function evaluation, a gradient and a Jacobian
  are. They are applied when results are plotted, not when optimizers are run.
- **Benchmark results** are stored in one object that can be saved, loaded, merged and
  filtered. A new plot, another cost model or one more optimizer never requires running
  the other optimizers again.
- **Plots and reports** show clearly where a comparison is limited, for example because
  an optimizer ran out of evaluations. There are new plots for questions that we cannot
  answer today.
- **Benchmark sets** cover all types of optimizers in optimagic, as well as problems
  that practitioners struggle with. Currently, all sets consist of unconstrained
  least-squares problems.

Some preliminary work is needed for this: complete optimization histories, one function
that creates every `OptimizeResult`, and fixes in several algorithms. The proposal ends
with a plan of small pull requests. All breaking changes are made before version
`0.6.0`.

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

## Motivation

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

**Not part of this proposal**

- Everything about log files. This is covered in [EP-05](#eeplogging), which can be
  implemented before or after this one.
- A report on whether optimizers stop at the right time.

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
- Evaluations that were submitted together are already split into batches that fit on
  the available cores. We cannot calculate afterwards what would have happened with more
  cores.
- Failed evaluations are not marked.

**Proposal**

- `History` gets the fields `n_free` and `solver_type`. Scalar optimizers use gradients;
  least-squares and likelihood optimizers use Jacobians.
- The stop time is taken after all functions were evaluated.
- `batches` contains the evaluations that were submitted together. The cost model
  decides on how many cores they are done.
- An evaluation that raised an error is marked as failed.

We do not store how a derivative was calculated. The cost model determines its price, no
matter whether it was a numerical derivative, automatic differentiation or a closed form
solution.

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

`ProblemInfo` contains everything that is known when the optimization starts: direction,
start parameters, start value, name of the algorithm and number of free parameters.

For an unfinished optimization, the result is filled as follows:

| **Field**                                                       | **Value**                                     |
| --------------------------------------------------------------- | --------------------------------------------- |
| `params`, `fun`                                                 | best evaluation so far                        |
| `start_params`, `start_fun`, `algorithm`, `direction`, `n_free` | same as for a finished optimization           |
| `history`, `convergence_report`, `n_fun_evals`, `n_jac_evals`   | based on the evaluations so far               |
| `success`                                                       | `False`                                       |
| `message`                                                       | explains that the optimization did not finish |
| all others                                                      | `None`                                        |

`OptimizeResult` gets the new field `finished: bool`. `minimize` and `maximize` still
raise an error if an optimization fails. `run_benchmark` uses an internal variant that
returns the unfinished result together with the error.

### Fixes in algorithms

`run_benchmark` relies on algorithms that respect their stopping criteria, can turn off
their convergence criteria and collect a history. Several algorithms don't. They are
listed in [a separate document](ep-04-algorithms-to-fix.md), together with what has to
be changed.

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

## Cost models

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
- We cannot answer "what if" questions: What if we had more cores? What if we used
  automatic differentiation instead of numerical derivatives? Would a derivative-free
  optimizer be better if there was no closed form derivative?

### Proposal

A cost model contains the price of each type of evaluation:

```python
@dataclass(frozen=True, kw_only=True)
class CostModel:
    fun: float = 1.0
    gradient: float | None = None
    jacobian: float | None = None
    n_cores: int = 1
    n_params: int | None = None
    label: str = "Function evaluations or equivalent"

    @property
    def gradient_cost(self) -> float:
        if self.gradient is not None:
            return self.gradient
        return self.fun * min(4, self.n_params)

    @property
    def jacobian_cost(self) -> float:
        if self.jacobian is not None:
            return self.jacobian
        return self.fun * self.n_params
```

- **Default prices** describe automatic differentiation. In practice, a gradient
  typically costs two to three function evaluations and at most six
  ([Baydin et al., 2018](https://arxiv.org/abs/1502.05767)). We use four, or `n` if
  there are fewer than four parameters. A Jacobian costs about one function evaluation
  per parameter
  ([lecture notes](https://cseweb.ucsd.edu/~tzli/cse291/sp2024/lectures/03_forward_mode.pdf)).
- **The number of parameters** is part of the cost model, because prices depend on it.
  Users leave it at `None`. optimagic sets it to the number of free parameters of each
  problem.
- **Evaluating the function and its derivative together** costs the sum of both.
- **Parallel evaluations:** The evaluations of one batch are distributed over `n_cores`
  cores. The batch costs as much as the core that finishes last. With one core, this is
  the sum of all prices.
- **Other rules** are possible by creating a subclass:

```python
class CentralDifferences(CostModel):
    @property
    def gradient_cost(self) -> float:
        return self.fun * 2 * self.n_params

    @property
    def jacobian_cost(self) -> float:
        return self.fun * 2 * self.n_params
```

The argument `cost_model` replaces `runtime_measure` in all plots and reports. For
common cases, it can be a string:

| **Value**              | **Gradient** | **Jacobian** | **Use case**                                              |
| ---------------------- | ------------ | ------------ | --------------------------------------------------------- |
| `"autodiff"` (default) | `min(4, n)`  | `n`          | derivatives from automatic differentiation                |
| `"numerical"`          | `n`          | `n`          | derivatives from forward differences                      |
| `"fun_evaluations"`    | 0            | 0            | what we count today; only compares optimizers of one type |
| `"walltime"`           | measured     | measured     | time since the start, including the time in the optimizer |

`"n_batches"` is replaced by a cost model with many cores.

**The cost model only changes how a run is counted.** Some optimizers choose different
points if they have more cores or more precise derivatives. In that case, there have to
be separate runs. This is explained in the documentation.

### Reproducible run times

Users often want to know how long an optimization takes, not how many evaluations it
needs. For this, prices can be given in seconds. A new function measures them once:

```python
res = om.minimize(fun, params, algorithm="scipy_lbfgsb", jac=jac)

cost_model = om.timing.measure_cost_model(res)
# CostModel(fun=0.21, jacobian=None, gradient=0.65, label="Seconds")

om.criterion_plot(results, cost_model=cost_model)
```

It calculates the average duration of each type of evaluation from the history. The same
prices can then be used for all optimizers and on all computers.

### History plots

`criterion_plot` and `params_plot` get the argument `cost_model` with the same default
as the benchmark plots. This changes the x-axis for all optimizations that use
derivatives. These plots therefore show a warning if derivatives were used and
`cost_model` was not set. The warning says what changed and that
`cost_model="fun_evaluations"` restores the old behavior.

Log files don't contain the type of an evaluation. Plots that are created from a log
file keep showing the number of function evaluations until [EP-05](#eeplogging) is
implemented.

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
[list of algorithms to fix](ep-04-algorithms-to-fix.md).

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
    ) -> BenchmarkResults: ...

    def rename_optimizers(self, names: Mapping[str, str]) -> BenchmarkResults: ...

    def save(self, path: str | Path) -> None: ...

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResults: ...
```

- **`problems`** contains what is needed to judge results: number of parameters, start
  parameters, start value, solution, tags and settings such as noise. It does not
  contain the functions.
- **`merge`** raises an error if two different problems have the same name or if the
  same key occurs twice. Users can rename optimizers first, for example to compare two
  versions of the same algorithm.
- **Plots and reports** get the results as only positional argument, e.g.
  `om.profile_plot(results)`.

A single result looks as follows:

```python
@dataclass(frozen=True)
class BenchmarkResult:
    optimize_result: OptimizeResult
    noise_free_fun: NDArray[np.float64]
    params_distance: NDArray[np.float64] | None
    constraint_violation: NDArray[np.float64] | None
    end: Literal["stopped", "budget", "error"]
    run_info: BenchmarkRunInfo
    traceback: str | None = None
```

- `noise_free_fun`, `params_distance` and `constraint_violation` have one entry per
  evaluation. They are calculated directly after the optimization, while the benchmark
  function is still available. The distance is the one to the known solution.
- `end` states whether the optimizer stopped by itself, reached the maximum number of
  evaluations or raised an error.
- `run_info` contains the settings of the run (`max_evaluations`, `disable_convergence`,
  `seed`), the versions of optimagic and the package that contains the optimizer, the
  date and an identifier of the run. If results from different runs are compared by wall
  time, there is a warning.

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

## Benchmark sets

### Current situation

There are four sets: `"more_wild"`, `"cartis_roberts"`, `"example"` and `"estimagic"`.

**Problems**

- They only contain unconstrained least-squares problems.
- `"estimagic"` mixes problems of very different sizes and purposes.
- It is not documented what a set is good for.
- A `BenchmarkFunction` cannot be used to create new problems, because it does not
  contain reasonable parameters. In tranquilo-dev, additional start points were drawn
  for each problem because results with few problems were not reliable.

(ep04-benchmark-function)=

### Information in a `BenchmarkFunction`

We want to create problems with different numbers of parameters and different start
points from one function. `BenchmarkFunction` therefore gets the following methods and
attributes. All of them are optional.

| **Name**                  | **Content**                                                                |
| ------------------------- | -------------------------------------------------------------------------- |
| `default_start_params(n)` | the start parameters from the literature                                   |
| `start_region(n)`         | bounds of a region from which random start parameters can be drawn         |
| `search_region(n)`        | finite bounds that contain the global minimum; needed by global optimizers |
| `solution(n)`             | the known solution                                                         |
| `recommended_n_params`    | numbers of parameters for which the function is a good test case           |
| `tags`                    | properties such as `"narrow_valley"` or `"many_local_minima"`              |

The region for start parameters is not the same as the bounds of the function. Outside
of the bounds, the function cannot be evaluated.

With this information, new problems can be created:

```python
function = om.benchmarking.Rosenbrock()

problem = function.create_problem(n_params=10)
problems = function.create_random_problems(n_params=10, n_problems=5, seed=0)
```

`get_benchmark_problems` gets the argument `n_start_points`. The first start point is
always the one from the literature. Others are drawn from the start region.

### Proposed sets

Each set contains about 20 to 50 problems, except where the literature defines a
different number. Its documentation states for which optimizers and questions it is
meant, where the problems come from and how many parameters they have.

**General sets**

| **Name**                  | **Content**                                                  | **Source** |
| ------------------------- | ------------------------------------------------------------ | ---------- |
| `"scalar_small"`          | smooth functions with few parameters, not least-squares      | CUTEst     |
| `"scalar_large"`          | smooth functions with about 50 to several hundred parameters | CUTEst     |
| `"bounded"`               | problems with bounds that matter at the solution             | CUTEst     |
| `"nonlinear_constraints"` | problems with nonlinear equality or inequality constraints   | CUTEst     |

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
  functions have a search region and a known minimum.
- **`"estimagic"`** is deprecated. Users can combine sets if they need a mix.

### How problems are implemented

All problems are part of optimagic and are not downloaded. We write each problem as
`BenchmarkFunction`, as in #751: the calculations are in private functions, and
derivatives have a closed form where this is reasonable. The code of S2MPJ is not copied
because it is generated automatically and hard to read.

Problems are selected with the following rules:

- The solution is known or can be calculated reliably.
- One evaluation is fast, so that complete benchmarks are possible on a laptop.
- Problems within a set are clearly different. Several versions of the same function are
  only used if they pose different difficulties.
- No problem is chosen or excluded because of the performance of a particular optimizer.

Each function is tested against its original definition. The script in
`.tools/benchmark_references` already does this for the existing sets. It reads the
original CUTEst files. If it does not support all features of a file, the values are
calculated with S2MPJ. Derivatives are compared to numerical derivatives.

### Concerns of practitioners

Some concerns can be added to any problem. For these, `BenchmarkProblem` already has
`with_noise` and `with_scaling`, and similar methods are added.
[OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf) (Huang, Ragonneau
and Zhang, 2026) uses the same approach. Other concerns need their own problems.

| **Concern**                                   | **In benchmarks**                             | **What optimagic offers**                          |
| --------------------------------------------- | --------------------------------------------- | -------------------------------------------------- |
| Parameters have very different magnitudes     | `with_scaling` (exists)                       | `scaling` argument                                 |
| Function values are noisy                     | `with_noise` (exists)                         | noise-robust optimizers, step sizes of derivatives |
| Start parameters are far from the solution    | `with_start_params`                           | multistart, global optimizers                      |
| The function fails from time to time          | `with_failures`                               | `error_handling="continue"`                        |
| Function values are rounded                   | `with_rounding`                               | derivative-free optimizers                         |
| Some parameters are at their bounds           | `with_bounds`, set `"bounded"`                | optimizers that support bounds                     |
| Parameters have to fulfill constraints        | `with_constraints`, `"nonlinear_constraints"` | constraints that are handled by optimagic          |
| The function is undefined in some regions     | set `"undefined_regions"`                     | bounds, `error_handling="continue"`                |
| Simulated moments have jumps                  | set `"simulated_moments"`                     | derivative-free least-squares optimizers           |
| Some parameters are hardly identified         | set `"weakly_identified"`                     | reports on convergence and sensitivity             |
| There are many local minima                   | set `"global"`                                | multistart, global optimizers                      |
| The function is slow but there are many cores | `n_cores` in the cost model                   | parallel optimizers, `batch_evaluator`             |

Added bounds and constraints are chosen such that the known solution stays valid.
[Le Digabel and Wild (2015)](https://arxiv.org/abs/1505.07881) describe the types of
constraints that occur in practice. [SOLAR](https://arxiv.org/abs/2406.00140) is an
example of realistic problems that cannot be evaluated everywhere. The how-to guide on
benchmarking links each concern to the documentation of the feature that addresses it.

### Rust implementations

In the long run, benchmark functions could be implemented in
[optimagic-rust](https://github.com/optimagic-dev/optimagic-rust). This would make large
benchmarks faster and allow us to use the same problems in several languages.

- The Python functions stay and serve as reference. The Rust functions are tested
  against them.
- The interface does not change. A `BenchmarkFunction` can call a Rust function in `fun`
  and `jac`.
- The scope of optimagic-rust has to be extended. It currently only covers components of
  optimizers.

This is not part of the plan below. To make it easier, new functions should be pure
functions of arrays and numbers without optional dependencies.

(ep04-documentation)=

## Documentation

The how-to guide on benchmarking is rewritten. It explains

- which plot answers which question and how to choose a benchmark set,
- what cost models are, when to use which one and what they cannot show,
- why convergence criteria are turned off,
- how solid, dashed and horizontal lines in profiles are interpreted,
- why performance profiles only identify the best optimizer and that `comparison_plot`
  should be used to compare two optimizers,
- why problems of very different sizes should not be mixed blindly,
- why random algorithms need several repetitions,
- that all optimizers use their own default options, for example for the first step
  size, and that this influences the results,
- how to save and merge results.

## Breaking changes

All of these changes are made before version `0.6.0`.

- `criterion_plot` and `params_plot` include the cost of derivatives on the x-axis, with
  a warning. `cost_model="fun_evaluations"` restores the old behavior.
- `profile_plot`, `convergence_plot` and `rank_report` do the same, without a warning.
- `run_benchmark` returns `BenchmarkResults`. The keys have an additional entry for the
  repetition.
- All benchmark plots and reports only take `results` and no `problems`. The old call
  raises an error that explains the change.
- The default number of evaluations in `run_benchmark` depends on the number of
  parameters.
- `disable_convergence=True` turns off all convergence criteria.
- The default of `x_precision` is `1e-2`.
- The history fields of `BenchmarkResult` are removed.
- `optimagic.timing.CostModel` and the predefined cost models in this module are
  replaced.
- `History.batches` contains evaluations that were submitted together, independent of
  the number of cores.
- The option `disable_history` of `mark.minimizer` is removed.
- Some options of algorithms are renamed, see
  [the list of algorithms to fix](ep-04-algorithms-to-fix.md).

## Deprecations

The following deprecations become active in version `0.6.0`. The functionality is
removed in version `0.7.0`.

- `runtime_measure` is replaced by `cost_model`.
- `max_criterion_evaluations` in `run_benchmark` is renamed to `max_evaluations`.
- The benchmark set `"estimagic"`.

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
1. **What do second derivatives cost?** This has to be decided when
   [#761](https://github.com/optimagic-dev/optimagic/pull/761) is merged.

(ep04-plan)=

## Plan for pull requests

Each of the following pull requests can be done by one person or agent, and can be
reviewed and merged on its own.

**Rules for all pull requests**

- Read this proposal, the [contributor guide](how_to_contribute.md) and the
  [style guide](styleguide.md) first.
- Stay within the described scope. If the design in this proposal does not work, stop
  and discuss it in the pull request instead of inventing a different one.
- Add tests that fail without the change. Values in tests of plots and reports are
  calculated by hand on small examples.
- Update docstrings, the documentation and `CHANGES.md`. Breaking changes are listed
  separately.
- Run the affected tests while working and `pixi run tests` at the end.

**Overview**

| **No.** | **Pull request**                                | **Needs**   | **Before 0.6.0** |
| ------- | ----------------------------------------------- | ----------- | ---------------- |
| 1       | Fix errors in benchmark plots                   |             | yes              |
| 2       | Evaluation limits of pygmo algorithms           |             | yes              |
| 3       | Evaluation limits and other fixes in algorithms |             | yes              |
| 4       | Histories for all algorithms                    |             | yes              |
| 5       | Names of convergence options                    |             | yes              |
| 6       | Turn off all convergence criteria               | 5           | yes              |
| 7       | Complete histories                              |             | yes              |
| 8       | One function for every `OptimizeResult`         |             | yes              |
| 9       | Cost models                                     | 7           | yes              |
| 10      | Cost models in history plots                    | 9           | yes              |
| 11      | `BenchmarkResults`                              | 1, 7, 8     | yes              |
| 12      | Judging results and cost models in benchmarks   | 9, 11       | yes              |
| 13      | Default budget                                  | 2, 3, 6, 11 | yes              |
| 14      | Extend `profile_plot`                           | 12          | no               |
| 15      | Extend `convergence_plot`                       | 12          | no               |
| 16      | Save and load results                           | 11          | no               |
| 17      | Repetitions                                     | 12          | no               |
| 18      | `solution_cost_plot`                            | 12          | no               |
| 19      | `accuracy_plot`                                 | 12          | no               |
| 20      | `benchmark_summary` and `comparison_plot`       | 12          | no               |
| 21      | Information in `BenchmarkFunction`              |             | no               |
| 22      | Methods that add difficulties                   | 21          | no               |
| 23      | General benchmark sets (four pull requests)     | 21          | no               |
| 24      | Special benchmark sets (five pull requests)     | 21          | no               |
| 25      | How-to guide                                    | 14 to 20    | no               |
| 26      | Workers don't receive the history               |             | no               |

Numbers 1 to 5, 7, 8, 21 and 26 can start immediately and in parallel. Numbers 14 to 20
are independent of each other, but several of them change `visualization/backends.py`.
Numbers 4, 7, 8 and 26 are also needed for [EP-05](#eeplogging) and are only done once.

### 1. Fix errors in benchmark plots

- **Needs:** nothing.
- **Changes:** Wall time is relative to the start of the optimization. Counting starts
  at one. `profile_plot` works if nothing was solved. `NaN` does not erase curves.
  Integers are accepted as precision. An algorithm without history does not stop
  `run_benchmark`. Colors are the same in all plots. The documentation does not call
  performance profiles data profiles. `"estimagic"` is deprecated.
- **Files:** `benchmarking/run_benchmark.py`,
  `benchmarking/process_benchmark_results.py`, `benchmarking/get_benchmark_problems.py`,
  `visualization/profile_plot.py`, `visualization/convergence_plot.py`,
  `how_to_benchmarking.ipynb`.
- **Done when:** There is one test per error. For wall time, the test runs the same two
  optimizers in both orders.

### 2. Evaluation limits of pygmo algorithms

- **Needs:** nothing.
- **Changes:** All changes in the section on pygmo in the
  [list of algorithms to fix](ep-04-algorithms-to-fix.md).
- **Files:** `optimizers/pygmo_optimizers.py`.
- **Done when:** A test runs each pygmo algorithm with two different limits and counts
  the calls of the function. No algorithm exceeds the limit by more than one generation.

### 3. Evaluation limits and other fixes in algorithms

- **Needs:** nothing.
- **Changes:** All other algorithms in the section on evaluation limits in the same
  list. In addition, `pounders` works with start parameters close to upper bounds, and
  `nevergrad_randomsearch` gets the option `seed`. `Py-BOBYQA` should be coordinated
  with [#746](https://github.com/optimagic-dev/optimagic/pull/746) and `bhhh` with
  [#728](https://github.com/optimagic-dev/optimagic/pull/728).
- **Files:** `optimizers/`.
- **Done when:** The test from number 2 covers all algorithms. Algorithms that cannot
  respect a limit are listed in the test with a reason. Another test starts `pounders`
  at an upper bound.

### 4. Histories for all algorithms

- **Needs:** nothing.
- **Changes:** Issues [#768](https://github.com/optimagic-dev/optimagic/issues/768) and
  [#769](https://github.com/optimagic-dev/optimagic/issues/769). `neldermead_parallel`
  needs two batches per iteration, see [EP-05](#ep05-algorithms). Remove the option
  `disable_history` of `mark.minimizer`, because no algorithm needs it anymore.
- **Files:** `optimizers/scipy_optimizers.py`, `optimizers/neldermead.py`, `mark.py`,
  `optimization/algorithm.py`.
- **Done when:** For all algorithms, the number of function evaluations in the history
  is equal to the number of calls if no numerical derivatives are used, on one and on
  several cores.

### 5. Names of convergence options

- **Needs:** nothing.
- **Changes:** Rename the options in the section on names in the list of algorithms to
  fix. Correct types that allow 0 although the algorithm does not.
- **Files:** `optimizers/`.
- **Done when:** Using an old name raises an error that contains the new one. A test
  checks that all options that contain `tol` either follow the naming rules or are
  listed with a reason.

### 6. Turn off all convergence criteria

- **Needs:** 5.
- **Changes:** `disable_convergence=True` finds options by their names, as described
  [above](#ep04-convergence). Algorithms that raise an error because they cannot improve
  any further return their best point instead.
- **Files:** `benchmarking/run_benchmark.py`, `optimizers/nlopt_optimizers.py`.
- **Done when:** All algorithms run on one problem without errors. For algorithms with
  tolerances, a test checks that all of them were changed. Powell solves at least as
  many Moré-Wild problems as with its default options.

### 7. Complete histories

- **Needs:** nothing.
- **Changes:** All changes in the section on [complete histories](#ep04-histories).
- **Files:** `optimization/history.py`, `optimization/internal_optimization_problem.py`,
  `optimization/multistart.py`.
- **Done when:** Tests with slow functions check the durations for `fun`, `jac` and both
  together, on one and several cores. Another test checks that a batch with ten
  evaluations is one batch, independent of the number of cores.

### 8. One function for every `OptimizeResult`

- **Needs:** nothing.
- **Changes:** Add `create_optimize_result` and use it in `minimize` and multistart. Add
  the field `finished` and the internal variant of `minimize` that returns an unfinished
  result.
- **Files:** `optimization/process_results.py`, `optimization/optimize.py`,
  `optimization/multistart.py`, `optimization/algorithm.py`,
  `optimization/optimize_result.py`.
- **Done when:** All existing tests pass. New tests check start parameters of each local
  optimization, the signs for `maximize`, and that an optimization that fails after some
  evaluations returns these evaluations. #553 can be closed.

### 9. Cost models

- **Needs:** 7.
- **Changes:** Replace `CostModel`, add the predefined cost models and
  `measure_cost_model`. `History` calculates the cost of its entries.
- **Files:** `timing.py`, `optimization/history.py`.
- **Done when:** Tests compare the costs of short histories to values calculated by
  hand: for each predefined cost model, for gradients and Jacobians, for one, two and
  many cores, and for a subclass.

### 10. Cost models in history plots

- **Needs:** 9.
- **Changes:** `criterion_plot` and `params_plot` get the argument `cost_model` and the
  warning. The axis label comes from the cost model.
- **Files:** `visualization/history_plots.py`, `how_to_visualize_histories.ipynb`.
- **Done when:** The warning is only shown if derivatives were used and `cost_model` was
  not set. With `"fun_evaluations"`, plots are the same as before. Plots from log files
  do not change. [#547](https://github.com/optimagic-dev/optimagic/issues/547) can be
  closed when number 12 is done as well.

### 11. `BenchmarkResults`

- **Needs:** 1, 7 and 8.
- **Changes:** Add `BenchmarkResults`, `BenchmarkKey`, `BenchmarkProblemInfo` and
  `BenchmarkRunInfo` with the methods `merge`, `subset` and `rename_optimizers`. Change
  `BenchmarkResult`. `run_benchmark` returns the new class. All plots and reports only
  take `results`. Unfinished results are kept. `OptimizeOptions` gets `error_handling`.
- **Files:** `benchmarking/`, `optimization/optimize_options.py`,
  `visualization/profile_plot.py`, `visualization/convergence_plot.py`.
- **Done when:** Merging the results of two runs gives the same plots as one run.
  Conflicts between problems or keys raise an error. An optimizer that fails after some
  evaluations has a history. The old call with two arguments raises a helpful error.

### 12. Judging results and cost models in benchmarks

- **Needs:** 9 and 11.
- **Changes:** Add `get_benchmark_data` and `get_solution_costs` and use them
  everywhere. Replace `runtime_measure` by `cost_model`. Add `max_cost`, `return_data`,
  `BenchmarkSolution.identified`, the rule for constraints and the new default for
  `x_precision`.
- **Files:** `benchmarking/`, `visualization/profile_plot.py`,
  `visualization/convergence_plot.py`.
- **Done when:** Costs and solved problems are tested on results written by hand. With
  `"fun_evaluations"`, profiles are the same as after number 1. A point that violates a
  constraint never solves a problem.

### 13. Default budget

- **Needs:** 2, 3, 6 and 11.
- **Changes:** Rename `max_criterion_evaluations`, accept a function of the number of
  parameters and set the new default. Add `store_params`.
- **Files:** `benchmarking/run_benchmark.py`.
- **Done when:** The pull request contains measurements of run time, memory and file
  size for `"more_wild"` and `"cartis_roberts"` with one fast and one slow optimizer.
  The default is confirmed or changed based on them.

### 14. Extend `profile_plot`

- **Needs:** 12.
- **Changes:** All changes in the section on [`profile_plot`](#ep04-profile-plot),
  except for data profiles. If the open question on data profiles is decided, they are
  included.
- **Files:** `visualization/profile_plot.py`, `visualization/backends.py`.
- **Done when:** The lines, including the point where they become dashed, are tested on
  a small example. Plots work with all backends for one and several tolerances.

### 15. Extend `convergence_plot`

- **Needs:** 12.
- **Changes:** Logarithmic axis, markers at the end of lines, lines for repetitions.
- **Files:** `visualization/convergence_plot.py`, `visualization/backends.py`.
- **Done when:** There is a test for each type of marker. Plots work with all backends.

### 16. Save and load results

- **Needs:** 11.
- **Changes:** Add `save` and `load` for both formats and document the stable format.
- **Files:** `benchmarking/`, one new file for the stable format.
- **Done when:** Plots of results that were saved and loaded are the same as before, for
  both formats and all problem types. A small file in the stable format is part of the
  tests and has to stay readable. Files from an incompatible version raise a helpful
  error.

### 17. Repetitions

- **Needs:** 12.
- **Changes:** Add `n_repetitions` and `seed`. Profiles and reports weight repetitions.
- **Files:** `benchmarking/`, `visualization/profile_plot.py`.
- **Done when:** The same seed leads to the same results, also if other optimizers are
  added or several cores are used. Algorithms without seed run once. The weights are
  tested on a small example.

### 18. Add `solution_cost_plot`

- **Needs:** 12.
- **Files:** one new file in `visualization/`, `visualization/backends.py`.
- **Done when:** The data is tested on a small example with an unsolved problem. The
  plot works with all backends and is part of the reference documentation.

### 19. Add `accuracy_plot`

- **Needs:** 12.
- **Changes:** Add the plot and remove `deviation_plot`.
- **Files:** one new file in `visualization/`, `visualization/deviation_plot.py`.
- **Done when:** As for number 18. In addition, there is a test for a problem that was
  solved exactly, because the number of correct digits is then infinite.

### 20. Add `benchmark_summary` and `comparison_plot`

- **Needs:** 12.
- **Files:** `benchmarking/benchmark_reports.py`, one new file in `visualization/`,
  `visualization/backends.py`.
- **Done when:** As for number 18. In addition, there is a test for problems that were
  only solved by one of the two optimizers.

### 21. Information in `BenchmarkFunction`

- **Needs:** nothing.
- **Changes:** Add the methods and attributes from the
  [table above](#ep04-benchmark-function), `create_problem`, `create_random_problems`
  and the argument `n_start_points`. Fill in the information for the Moré-Wild and
  Cartis-Roberts functions.
- **Files:** `benchmarking/benchmark_problem.py`, `benchmarking/more_wild.py`,
  `benchmarking/cartis_roberts.py`, `benchmarking/get_benchmark_problems.py`.
- **Done when:** Tests check for all functions that they can be evaluated in the whole
  start region and that known solutions are inside the search region. The existing sets
  do not change.

### 22. Methods that add difficulties

- **Needs:** 21.
- **Changes:** Add `with_start_params`, `with_failures`, `with_rounding`, `with_bounds`
  and `with_constraints` to `BenchmarkProblem`. This includes issue
  [#764](https://github.com/optimagic-dev/optimagic/issues/764).
- **Files:** `benchmarking/benchmark_problem.py`, `benchmarking/scaling.py`.
- **Done when:** All methods can be combined. Tests check that the known solution
  fulfills the added bounds and constraints and has the correct function value.

### 23. General benchmark sets

- **Needs:** 21. The set with nonlinear constraints also needs 12.
- **Changes:** Four separate pull requests for `"scalar_small"`, `"scalar_large"`,
  `"bounded"` and `"nonlinear_constraints"`. Each one starts with a list of problems for
  review: name, number of parameters, difficulty, source of the solution and why it was
  selected. Functions are only implemented when the list is approved. If a set has more
  than 25 new functions, it is split into two pull requests.
- **Files:** one new file per set in `benchmarking/`, `.tools/benchmark_references/`,
  `tests/optimagic/benchmarking/reference_values/`.
- **Done when:** All functions agree with their original definition, derivatives agree
  with numerical ones, and no optimizer finds a better value than the stored solution.
  At least three suitable optimizers run on the whole set, and the profile is part of
  the pull request.

### 24. Special benchmark sets

- **Needs:** 21. `"undefined_regions"` also needs 11.
- **Changes:** Five separate pull requests for `"global"`, `"likelihood"`,
  `"undefined_regions"`, `"simulated_moments"` and `"weakly_identified"`. `"likelihood"`
  is based on #722. As for number 23, each one starts with a list for review.
- **Files:** one new file per set in `benchmarking/`.
- **Done when:** As for number 23. The functions in `"global"` are tested against values
  from the COCO platform. For own functions, the documentation explains the difficulty
  and the known solution is derived or calculated with several optimizers.

### 25. How-to guide

- **Needs:** 14 to 20. Benchmark sets are added when they are finished.
- **Changes:** Rewrite the guide as described in the section on
  [documentation](#ep04-documentation).
- **Files:** `docs/source/how_to/how_to_benchmarking.ipynb`.
- **Done when:** All points are covered and the notebook runs without errors.

### 26. Workers don't receive the history

- **Needs:** nothing.
- **Changes:** See [above](#ep04-parallel) and number 1 of [EP-05](#ep05-plan). It
  should be done before long benchmarks with parallel optimizers.

## References

- Baydin, Pearlmutter, Radul and Siskind (2018),
  [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767)
- Beiranvand, Hare and Lucet (2017),
  [Best practices for comparing optimization algorithms](https://arxiv.org/abs/1709.08242)
- Dolan and Moré (2002),
  [Benchmarking optimization software with performance profiles](https://arxiv.org/abs/cs/0102001)
- Gould and Scott (2016),
  [A note on performance profiles for benchmarking software](https://centaur.reading.ac.uk/74694/1/perform_toms.pdf)
- Gratton and Toint (2024),
  [S2MPJ and CUTEst optimization problems for Matlab, Python and Julia](https://arxiv.org/abs/2407.07812)
- Hansen, Auger, Brockhoff, Tušar and Tušar (2016),
  [COCO: Performance Assessment](https://arxiv.org/abs/1605.03560)
- Huang, Ragonneau and Zhang (2026),
  [OptiProfiler](https://opthuang.github.io/documents/optiprofiler.pdf)
- Le Digabel and Wild (2015),
  [A taxonomy of constraints in simulation-based optimization](https://arxiv.org/abs/1505.07881)
- Moré and Wild (2009),
  [Benchmarking derivative-free optimization algorithms](https://www.mcs.anl.gov/~wild/dfo/benchmarking/ceperf.pdf)
- Shi, Xuan, Oztoprak and Nocedal (2023),
  [On the numerical performance of derivative-free optimization methods based on finite-difference approximations](https://arxiv.org/abs/2102.09762)
- [SOLAR](https://arxiv.org/abs/2406.00140), a collection of simulation-based benchmark
  problems
