# 34. Classes for benchmark problems

**Needs:** [33](pr-33-correct-benchmark-functions.md) and
[#722](https://github.com/optimagic-dev/optimagic/pull/722) (likelihood sets).

## Changes

Replace the dictionaries that describe a problem by `BenchmarkFunction`, `RawProblem`,
`BenchmarkProblem` and `BenchmarkSolution`. Add `BenchmarkNoise` and `BenchmarkScaler`
with their implementations, and the arguments `noise` and `scaling` of
`get_benchmark_problems`. The old arguments for noise and scaling are deprecated until
version `0.7.0`. All new classes are in the namespace `om.benchmarking`. The problems
from #722 are converted as well.

The interface is described in the [EP](#ep04-benchmark-function). `version`,
`start_region`, `family`, `split`, `shift`, `jumps` and `undefined_regions` are added by
later pull requests. The interface differs from [#751](#ep04-plan-751), so only parts of
the code can be used:

- **Use:** `noise.py`, `scaling.py`, the attributes and methods of `BenchmarkFunction`
  including their docstrings, the processing of deprecated arguments, most of
  `test_noise.py` and `test_scaling.py`, and the values of `differentiable`, `convex`
  and `multimodal` for all 65 functions.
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
    seed: int | None = None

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
- **Noise:** Each access of `fun` creates a new random number generator, so all
  optimizers see the same noise. Each problem gets its own seed, so the noise does not
  depend on which other problems are used.
- **Read-only arrays:** Problems are shared between all users of a set. Start parameters
  and solutions are therefore read-only, as in #751.
- **Names:** `get_benchmark_problems` adds a suffix for each difficulty, for example
  `rosenbrock_good_start_with_scaling_and_noise`. The order is always the one in which
  difficulties are applied. `exclude` uses the names without suffix. The problems in
  `"estimagic"` that end with `_with_steps` keep their names.
- **Scaling with constraints** raises an error until the third pull request of
  [number 22](pr-22-arguments-that-add-difficulties.md).
- **Additional information:** `info` in the dictionaries of #722 describes, for example,
  how strongly the data violate the assumptions. It becomes a field of `RawProblem`.

## Be careful

- **Likelihood functions:** Contributions are added up without squaring them. #722
  corrects this in `run_benchmark`. Do not lose the correction.

- **Derivatives:** The problems from #722 have closed form derivatives. Until
  [number 35](pr-35-optimize-options.md), `run_benchmark` passes them to the optimizers
  as before.

- **Imports:** Problem sets are only imported when they are used, to keep
  `import optimagic` fast.

- Everything has to be picklable, because benchmarks can run in parallel.

## Done when

- `om.get_benchmark_problems` returns the same problems as before, with the same
  function values, for all sets and with noise and scaling. Only the names of problems
  with a difficulty change.
- The old arguments give the same problems as the new ones and show a `FutureWarning`.
- Difficulties can be combined, and the order in which they are set does not matter.
