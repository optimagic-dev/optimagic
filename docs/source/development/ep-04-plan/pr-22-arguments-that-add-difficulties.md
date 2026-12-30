# 22. Arguments that add difficulties

**Needs:** [21](pr-21-information-in-benchmark-function.md).

## Changes

Add the new arguments from the section on
[difficulties from practice](#ep04-difficulties) to `get_benchmark_problems`. There are
two separate pull requests:

1. `undefined_regions` and `plateaus`
1. `random_shift`, see the section on [overfitting](#ep04-overfitting)

There are no arguments for bounds and constraints. They get their own sets in
[number 23](pr-23-general-benchmark-sets.md), because they have to change the solution.

Do not add public methods such as `with_plateaus` to `BenchmarkProblem`. Whether
`with_noise` and `with_scaling` stay public is decided in the review of #751.

## Files

`benchmarking/get_benchmark_problems.py`, `benchmarking/benchmark_problem.py` and one
new file per base class, as for `noise.py`.

## Interfaces

Both base classes work with the parameters of the original problem, before scaling.

```python
class BenchmarkUndefinedRegions(ABC):
    @abstractmethod
    def contains(self, params, start_params, solution_params) -> bool: ...


class BenchmarkPlateaus(ABC):
    @abstractmethod
    def evaluate(self, fun, params, solution_params) -> float | NDArray[np.float64]: ...
```

There are two implementations of each:

```python
@dataclass(frozen=True)
class HalfSpaceUndefinedRegions(BenchmarkUndefinedRegions):
    """Everything behind a plane is undefined."""

    distance: float = 0.1
    """Distance between the solution and the plane, relative to the distance between
    the start parameters and the solution."""


@dataclass(frozen=True)
class BallsUndefinedRegions(BenchmarkUndefinedRegions):
    """Several balls with random centers are undefined.

    Balls that contain the start parameters or the solution are drawn again.
    """

    n_balls: int = 10

    radius: float = 0.1
    """Relative to the distance between the start parameters and the solution."""

    seed: int = 0


@dataclass(frozen=True)
class RoundedParamsPlateaus(BenchmarkPlateaus):
    """Call fun at solution + step_size * round((params - solution) / step_size)."""

    step_size: float = 0.01


@dataclass(frozen=True)
class RoundedValuesPlateaus(BenchmarkPlateaus):
    """Round the function value, or each residual, relative to its value at the
    solution."""

    step_size: float = 0.01
```

The default values are suggestions. Check that they make the problems in `"more_wild"`
clearly more difficult, but not impossible to solve.

## Mistakes to avoid

- **Order:** undo the scaling, check whether the point is undefined, apply plateaus and
  evaluate the function, add noise.
- **Judging results:** `noise_free_fun` only removes the noise. Undefined regions and
  plateaus stay.
- **Derivatives:** `jac` returns `None` for problems with plateaus, because the closed
  form derivative belongs to the smooth function. It also has to respect undefined
  regions.
- **Rounded residuals:** If the residuals at the solution are not zero, rounding can
  lead to a lower sum of squares than at the solution. Set `exact=False` in this case.
- **`BenchmarkFunctionWithSteps`** from #751 rounds to three decimals and is only used
  for three problems in `"estimagic"`. New code uses `RoundedParamsPlateaus`.
- **Pickling:** All objects must be picklable because benchmarks can run in parallel.

## Done when

- All arguments can be combined with each other and with `noise` and `scaling`.
- For each argument, a test checks all problems with known parameters at the solution:
  the start parameters and the solution are valid, and the function value at the
  solution is unchanged.
- Problems without known parameters at the solution are left out, and one warning lists
  them.
- `om.get_benchmark_problems("more_wild")` without new arguments returns the same
  problems as before.
