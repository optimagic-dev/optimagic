# 22. Arguments that add difficulties

**Needs:** [21](pr-21-information-in-benchmark-function.md).

## Changes

Add the new arguments from the section on
[difficulties from practice](#ep04-difficulties) to `get_benchmark_problems`. There are
two separate pull requests:

1. `undefined_regions` and `jumps`
1. `random_shift`, see the section on [overfitting](#ep04-overfitting). It draws a
   vector for each problem and stores it as `shift`.

Each difficulty is a field of `BenchmarkProblem`. The raw problem never changes.

There are no arguments for bounds, constraints and kinks. They get their own sets in
[number 23](pr-23-general-benchmark-sets.md) and
[number 24](pr-24-special-benchmark-sets.md), because they change the solution or cannot
be added to arbitrary functions.

Do not add methods such as `with_jumps`. Users change difficulties with
`dataclasses.replace`.

## Files

`benchmarking/get_benchmark_problems.py`, `benchmarking/benchmark_problem.py` and one
new file per base class, as for `noise.py`.

## Interfaces

Both base classes work with the parameters of the original problem, before scaling.

```python
class BenchmarkUndefinedRegions(ABC):
    @abstractmethod
    def contains(self, params, start_params, solution_params) -> bool: ...


class BenchmarkJumps(ABC):
    @abstractmethod
    def evaluate(
        self, fun, params, solution_params, fun_scale
    ) -> float | NDArray[np.float64]: ...
```

`fun_scale` is the typical size of the function values. For least-squares problems, it
is the root mean square of the residuals at the start parameters. For all others, it is
the difference between the function values at the start parameters and the solution.
optimagic calculates it once per problem.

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
class RoundedValues(BenchmarkJumps):
    """Round the function value, or each residual, relative to its value at the
    solution. This is the standard version."""

    step_size: float = 0.01
    """Relative to fun_scale."""


@dataclass(frozen=True)
class RoundedParams(BenchmarkJumps):
    """Call fun at solution + step_size * round((params - solution) / step_size)."""

    step_size: float = 0.01
```

The default values are suggestions. Check that they make the problems in `"more_wild"`
clearly more difficult, but not impossible to solve. The test in the
[EP](#ep04-difficulties-test) used an absolute step size of 0.01 for the residuals. This
is too small for functions with large values and too large for functions with small
ones, which is why the step size is relative.

## Mistakes to avoid

- **Order:** undo the scaling and the shift, check whether the point is undefined, apply
  jumps and evaluate the function, add noise.
- **Names:** Each argument adds a suffix, as in
  [number 34](pr-34-classes-for-benchmark-problems.md): `with_shift`,
  `with_undefined_regions`, `with_jumps`.
- **Judging results:** `noise_free_fun` only removes the noise. Undefined regions and
  jumps stay.
- **Derivatives:** `jac` returns `None` for problems with jumps, because the closed form
  derivative belongs to the smooth function. It also has to respect undefined regions.
- **Rounded residuals:** If the residuals at the solution are not zero, rounding can
  lead to a lower sum of squares than at the solution. Set `exact=False` in this case.
- **Three problems in `"estimagic"`** are evaluated at parameters that are rounded to
  three decimals. New code uses `RoundedParams`.
- **Constraints:** `noise`, `jumps` and `undefined_regions` also work for problems with
  constraints. `scaling` and `random_shift` change the parameters and raise an error, as
  `scaling` already does since [number 34](pr-34-classes-for-benchmark-problems.md).
  Changing this is not part of the EP.
- **Pickling:** All objects must be picklable because benchmarks can run in parallel.

## Done when

- All arguments can be combined with each other and with `noise` and `scaling`.
- For each argument, a test checks all problems with known parameters at the solution:
  the start parameters and the solution are valid, and the function value at the
  solution is unchanged.
- Problems without known parameters at the solution are left out, and one warning lists
  them.
- All arguments work for a dictionary with own raw problems.
- `om.get_benchmark_problems("more_wild")` without new arguments returns the same
  problems as before.
