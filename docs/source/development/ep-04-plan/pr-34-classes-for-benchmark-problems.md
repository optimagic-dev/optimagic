# 34. Classes for benchmark problems

**Needs:** [33](pr-33-correct-benchmark-functions.md) and
[#722](https://github.com/optimagic-dev/optimagic/pull/722) (likelihood sets).

## Changes

Replace the dictionaries that describe a problem by `BenchmarkFunction`, `RawProblem`,
`BenchmarkProblem` and `BenchmarkSolution`. `get_benchmark_problems` returns a
`BenchmarkProblems` object, see the [EP](#ep04-own-problems). Add `BenchmarkNoise` and
`BenchmarkScaler` with their implementations, and the arguments `noise` and `scaling` of
`get_benchmark_problems`. The old arguments for noise and scaling are deprecated until
version `0.7.0`. All new classes are in the namespace `om.benchmarking`. The problems
from #722 are converted as well.

The interface is described in the [EP](#ep04-benchmark-function). `version`,
`start_region`, `family`, `split`, `shift`, `jumps` and `undefined_regions` are added by
later pull requests. The interface differs from [#751](#ep04-plan-751), so only parts of
the code can be used:

- **Use:** `noise.py`, `scaling.py`, the attributes and methods of `BenchmarkFunction`
  including their docstrings, the processing of deprecated arguments, most of
  `test_noise.py` and `test_scaling.py`, and the values of `differentiable` for all 65
  functions. `convex` and `multimodal` are not kept: nothing reads them.
- **Do not use:** `with_noise`, `with_scaling` and `BenchmarkFunctionWithSteps`.
- **Solutions** are part of the function from the beginning. #751 stores them in each
  problem. The two problems with `LinearRankOne` therefore have the same solution, but
  it is rounded differently.

Results stay dictionaries until [number 11](pr-11-benchmark-results.md). Do not use the
class `BenchmarkResult` from #751, because number 11 defines a different one.

## Files

`benchmarking/`, `mark.py`, `visualization/profile_plot.py`,
`visualization/convergence_plot.py`, `visualization/deviation_plot.py`,
`docs/source/reference/index.md`, `how_to_benchmarking.ipynb`.

## Example

This prototype shows how `BenchmarkProblem` calculates what the optimizer sees. It is
shortened to scaling and noise:

```python
@dataclass(frozen=True)
class BenchmarkProblem:
    raw: RawProblem
    scaler: BenchmarkScaler | None = None
    noise: BenchmarkNoise | None = None
    seed: int = 0

    @property
    def start_params(self):
        x = self.raw.start_params
        return x if self.scaler is None else self.scaler.scale(x)

    @property
    def fun(self):
        rng = np.random.default_rng(self.seed)
        return _ProblemFunction(self, rng)  # undo the scaling, evaluate, add noise
```

`replace(problem, scaler=None)` removes the scaling, and the order in which noise and
scaling are set does not matter.

## Background

- **Marks:** The type of a function (scalar, least-squares or likelihood) is set by
  applying the `om.mark` decorators to the subclass. It is inherited. `RawProblem` also
  accepts a plain Python function with a mark and converts it to a `BenchmarkFunction`.

- **Noise:** Each access of `fun` creates a new random number generator from
  `BenchmarkProblem.seed`, so all optimizers see the same noise. Each problem gets its
  own seed, so the noise does not depend on which other problems are used. Take `fun`
  once and call it many times: `problem.fun(x)` twice gives the same noise twice. The
  docstring says so. `run_benchmark` takes `fun` once per run, see
  [number 17](pr-17-repetitions.md) for repetitions.

- **Seeds:** The argument `seed` of `get_benchmark_problems` keeps accepting a number, a
  `numpy.random.Generator` or `None`, see the [EP](#ep04-seeds). Convert it to one
  number first: a number is used as it is, otherwise one number is drawn. The seed of a
  problem is derived from this number, the name of the raw problem and the purpose
  ("noise", later "start_points" and "shift"), for example with
  `np.random.SeedSequence`. Do not use `hash()` for names: it gives other numbers in
  every Python process. Use `zlib.crc32` or `hashlib`. Never pass a generator on to
  problems or workers. [Number 17](pr-17-repetitions.md),
  [21](pr-21-information-in-benchmark-function.md) and
  [22](pr-22-arguments-that-add-difficulties.md) use the same rule.

- **`RawProblem` shows what applies.** Bounds, constraints and the solution are filled
  in from the function when a raw problem is created, see the
  [EP](#ep04-benchmark-function). After that, nothing reads them from the function.

  - Recognize arguments that were left out with a private marker object, not with
    `None`. `bounds=None` means "no bounds" and `solution=None` means "not known".
  - The solution of the function is only used if both bounds and constraints were left
    out.
  - A plain Python function with a mark is converted to a `BenchmarkFunction`.
  - Raise an error if the number of parameters is not supported by the function, if
    bounds or solution have another length than the start parameters, or if the solution
    violates the bounds.
  - `dataclasses.replace` passes the filled-in values on, so they stay. To change the
    number of parameters, create a new raw problem.
  - `differentiable` is `None` for plain Python functions. A test checks that every
    function in optimagic sets it.

- **Read-only arrays:** Problems are shared between all users of a set. Start parameters
  and solutions are therefore read-only, as in #751.

- **Names:** A name is the name of the raw problem, then `_draw_` and a number for
  additional start points, then the suffix. The automatic suffix is `_with_` and the
  added difficulties, joined by `_and_`, in the order in which they are applied:
  `shift`, `scaling`, `undefined_regions`, `jumps`, `noise`. For example,
  `rosenbrock_good_start_draw_2_with_scaling_and_noise`. This pull request only knows
  `scaling` and `noise`; later ones insert their difficulty at its place. The argument
  `suffix` of `get_benchmark_problems` replaces the automatic suffix, without `_with_`:
  `suffix="strong_noise"` gives `rosenbrock_good_start_strong_noise`. It raises an error
  if no difficulty is added. `exclude` uses the names without suffix. The problems in
  `"estimagic"` that end with `_with_steps` keep their names.

- **`BenchmarkProblems`** follows `BenchmarkResults` from
  [number 11](pr-11-benchmark-results.md), which is merged later. Keep both alike.

  - It is a frozen dataclass and a `collections.abc.Mapping`. It has no methods that
    change it in place.
  - `merge` raises an error that lists the names that stand for two different problems.
    Do not compare problems with `==`: they contain arrays. Write one private function
    that compares two problems by their function and its version, start parameters,
    bounds, constraints, solution and difficulties. Number 11 uses the same function for
    `BenchmarkResults.merge`.
  - `subset` raises an error for names that do not exist and for an empty selection.
    `split` works from [number 27](pr-27-training-validation-test.md) on.
  - `rename` raises an error if an old name does not exist or a new name is already
    used.
  - `run_benchmark` and all functions that take problems accept `BenchmarkProblems` and
    a plain dictionary of `BenchmarkProblem` objects.

- **Scaling with constraints** raises an error until the third pull request of
  [number 22](pr-22-arguments-that-add-difficulties.md).

- **`info` of #722 is not kept.** The dictionaries of #722 have an entry `info`.
  `RawProblem` gets no such field, because no plot, report or result reads it. Its
  content goes to these places:

  | **Entry of `info`**                                          | **Where it goes**                                                                                        |
  | ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
  | `model`                                                      | the subclass of `BenchmarkFunction`, and `family` in [number 27](pr-27-training-validation-test.md)      |
  | `n_params`                                                   | the length of `start_params`                                                                             |
  | `start`                                                      | two raw problems whose names end with `_good_start` and `_bad_start`                                     |
  | `has_bounds`                                                 | `bounds` of the raw problem                                                                              |
  | `unique_solution`                                            | `BenchmarkSolution.params` is `None` if the solution is not unique                                       |
  | `other_local_optima`                                         | not kept, nothing reads it; mention it in the docstring of the function                                  |
  | `n_obs`, `misspecification`, `severity`, `opg_hessian_ratio` | attributes of the instance of the likelihood function, which also holds the data; tests of #722 use them |

## Be careful

- **`fun` returns additional information.** The function that a `BenchmarkProblem` gives
  to the optimizer returns a `FunctionValue` with
  `info={"noise_free_fun": ..., "constraint_violation": ...}`. `noise_free_fun` is the
  scalar value without noise, also for least-squares and likelihood problems.
  `constraint_violation` is `None` until
  [number 12](pr-12-judging-results-and-cost-models.md) calculates it. `fun_and_jac`
  returns the same `info`. [Number 11](pr-11-benchmark-results.md) reads both from the
  history. The value without noise is known before the noise is added, so nothing is
  evaluated twice.

- **Likelihood functions:** Contributions are added up without squaring them. #722
  corrects this in `run_benchmark`. Do not lose the correction.

- **Derivatives:** The problems from #722 have closed form derivatives. Until
  [number 35](pr-35-optimize-options.md), `run_benchmark` passes them to the optimizers
  as before.

- **Imports:** Problem sets are only imported when they are used, to keep
  `import optimagic` fast.

- Everything has to be picklable, because benchmarks can run in parallel.

## Done when

- Code that reads the result of `get_benchmark_problems` like a dictionary works:
  indexing, `len`, `in`, iteration, `keys`, `values` and `items`.
- `merge` keeps a problem that is part of both objects once and raises an error if a
  name stands for two different problems, for example for two sizes of noise. With
  `suffix`, the same two objects can be merged.
- `RawProblem(function, start_params)` has the bounds, constraints and solution of the
  function. With `bounds=None`, it has no bounds, and its solution is `None` unless one
  is passed. A solution outside of the bounds raises an error.
- `om.get_benchmark_problems` returns the same problems as before, with the same
  function values, for all sets and with scaling. Only the names of problems with a
  difficulty change. With noise, the random numbers differ from before, because each
  problem has its own seed. Its distribution is the same.
- Two calls with the same `seed` give the same noise for a problem, also if one of them
  requests other problems in addition, and in a new Python process. With `seed=None`,
  two calls give different noise, and each problem stores the number that was used.
- The old arguments give the same problems as the new ones and show a `FutureWarning`.
- Difficulties can be combined, and the order in which they are set does not matter.
