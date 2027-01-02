# 22. Arguments that add difficulties

**Needs:** [21](pr-21-information-in-benchmark-function.md). The first pull request also
needs [38](pr-38-failed-evaluations.md), see [below](#ep04-plan-undefined-derivatives).
The third pull request also needs the constraints from
[12](pr-12-judging-results-and-cost-models.md).

## Changes

Add the new arguments from the section on
[difficulties from practice](#ep04-difficulties) to `get_benchmark_problems`. There are
three separate pull requests:

1. `undefined_regions` and `jumps`
1. `random_shift`, see the section on [moving problems](#ep04-random-shift). It draws a
   vector for each problem and stores it as `shift`. The default is `False`.
1. `scaling` for problems with constraints, see [below](#ep04-plan-scaling-constraints).
   This implements [#764](https://github.com/optimagic-dev/optimagic/issues/764).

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

**Undefined points return `NaN`.** The function never raises an error for them.
Least-squares and likelihood functions return an array of `NaN` with their usual shape.
Closed form derivatives are `NaN` as well. Returning `NaN` instead of raising an error
matters: with the default `error_handling="raise"`, an error would also end the run of
an algorithm that can cope with undefined points.

(ep04-plan-undefined-derivatives)=

**What an optimizer receives** at an undefined point is decided in
[number 38](pr-38-failed-evaluations.md), for all algorithms:

| **Algorithm**                      | **`error_handling="raise"`**     | **`error_handling="continue"`** |
| ---------------------------------- | -------------------------------- | ------------------------------- |
| with `supports_failed_evaluations` | signal                           | signal                          |
| all others                         | error, the run has `end="error"` | penalty                         |

The signal is infinity as function value and `NaN` as derivative.

- **The default in `OptimizeOptions` is `"raise"`**, as in `minimize`. A run that ends
  with an error is judged by the evaluations before it.
- **Do not change these rules in `run_benchmark`** and do not work around them.
  Benchmarks show what users of `minimize` get.
- **The penalty and the signal are part of the history.** Both are worse than the value
  at the start parameters, so they never count as progress.
- **The documentation of the argument** says that most algorithms need
  `error_handling="continue"` on these problems, and that the penalty is the baseline
  for algorithms with their own solution.

**The plane of `HalfSpaceUndefinedRegions`** is perpendicular to the line from the start
parameters to the solution and lies behind the solution. With `direction` as the vector
from the start parameters to the solution, divided by its length, a point `x` is
undefined if `(x - solution) @ direction > distance * length`. An optimizer that
overshoots the solution therefore reaches the undefined region.

(ep04-plan-scaling-constraints)=

## Scaling with constraints

Today, a problem with constraints cannot be scaled. The constraints refer to the
original parameters, but the optimizer sees the scaled ones. The third pull request
converts the constraints, as the [EP](#ep04-scaling-constraints) describes.

`BenchmarkScaler` gets one optional method:

```python
class BenchmarkScaler(ABC):
    def factors(self, n_params: int) -> NDArray[np.float64] | None:
        """The constants by which scale multiplies the parameters.

        None if the scaler does anything else. Problems with linear constraints
        then raise an error.

        """
        return None
```

`LinspaceBenchmarkScaler` returns `np.linspace(min_scale, max_scale, n_params)`.

| **Constraint**   | **What happens**                                                                                                                                      |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| bounds           | scaled like parameters, as today                                                                                                                      |
| fixed parameters | nothing; they are fixed at the scaled start parameters                                                                                                |
| linear           | the weights are divided by the factors of the selected parameters; bounds and value stay the same                                                     |
| nonlinear        | the function is evaluated at the unscaled parameters; its derivative is multiplied by `unscale_derivative`, or calculated numerically if it is `None` |
| all others       | an error that names the constraint                                                                                                                    |

- **The shift comes first.** If a problem is moved and scaled, constraints are converted
  for the shift and then for the scaling, in the order in which parameters are
  converted.
- **Selectors:** The converted nonlinear constraint selects all parameters, because
  `unscale` needs the whole vector. Its derivative has zeros for parameters that the
  original constraint did not select.
- **Violations are measured in the original parameters**, with the original constraints,
  as [number 12](pr-12-judging-results-and-cost-models.md) defines them. The converted
  constraints are only what the optimizer sees.
- **The limit for linear constraints** in optimagic depends on their number, not on
  their weights. Scaling does not change which problems can be converted.
- **Not included:** equality, pairwise and increasing constraints could be written as
  linear constraints, but no benchmark set needs this. Probabilities and covariance
  matrices cannot be scaled at all.

## Mistakes to avoid

- **Order:** undo the scaling and the shift, check whether the point is undefined, apply
  jumps and evaluate the function, add noise.
- **Names:** Each argument adds its difficulty to the suffix, at the place that
  [number 34](pr-34-classes-for-benchmark-problems.md) defines: `shift`,
  `undefined_regions`, `jumps`. For example,
  `rosenbrock_good_start_with_shift_and_noise`.
- **Judging results:** `noise_free_fun` only removes the noise. Undefined regions and
  jumps stay.
- **Derivatives:** `jac` returns `None` for problems with jumps, because the closed form
  derivative belongs to the smooth function. It also has to respect undefined regions.
- **Rounded residuals:** If the residuals at the solution are not zero, rounding can
  lead to a lower sum of squares than at the solution. Set `exact=False` in this case.
- **Three problems in `"estimagic"`** are evaluated at parameters that are rounded to
  three decimals. New code uses `RoundedParams`.
- **Constraints:** `noise`, `jumps` and `undefined_regions` also work for problems with
  constraints. `scaling` raises an error until the third pull request.
- **The shift:** Each entry is `u * max(1, abs(x))`, where `u` is drawn uniformly
  between -0.5 and 0.5 and `x` is the start value of the parameter. The random numbers
  only depend on `seed` and the name of the raw problem, so the shift does not change if
  other problems are added or left out. They are derived as described under "Seeds" in
  [number 34](pr-34-classes-for-benchmark-problems.md). The function is evaluated at
  `params - shift`.
- **Shift with constraints:** Bounds and `start_region` are moved by the shift. A linear
  constraint keeps its weights, and its bounds or value change by the weighted sum of
  the shift of the selected parameters. A nonlinear constraint is evaluated at the
  selected parameters minus their shift, and its derivative does not change. All other
  types of constraints raise an error, because a shifted probability or covariance
  matrix is not valid. This is the case for `"likelihood_constrained"`.
- **Shift and additional start points:** Start points are drawn first and then moved.
- **Check undefined regions for every problem**, for all classes, also those of users.
  Call `contains` for the start parameters and the solution when the problem is created.
  If the solution or the original start parameters are undefined, raise an error that
  names the problem and says which of the two it is. A drawn start point that is
  undefined is drawn again, as [number 21](pr-21-information-in-benchmark-function.md)
  does for function values that are not finite. Both checks count towards the same limit
  of 100 attempts.
- **Our two classes never reject a point.** The plane and the balls are placed relative
  to the start parameters of each problem, also of those with drawn start points. The
  start points are therefore the same with and without `undefined_regions`. A test
  checks this.
- **Pickling:** All objects must be picklable because benchmarks can run in parallel.

## Done when

- All arguments can be combined with each other and with `noise` and `scaling`.
- For a problem with bounds, a linear and a nonlinear constraint, the shifted start
  point violates each of them by the same amount as the original one, and the function
  value at the shifted solution is unchanged.
- Two calls with the same `seed` give the same shift, also if one of them requests more
  problems.
- For each argument, a test checks all problems with known parameters at the solution:
  the start parameters and the solution are valid, and the function value at the
  solution is unchanged.
- Problems without known parameters at the solution are left out, and one warning lists
  them.
- A class of a user that declares the solution undefined raises an error that names the
  problem. One that declares half of the start region undefined gives start points that
  are all defined. `n_start_points=4` gives the same start points with and without
  `HalfSpaceUndefinedRegions` and `BallsUndefinedRegions`.
- With `undefined_regions`, an algorithm without `supports_failed_evaluations` that
  evaluates an undefined point ends with `end="error"` and keeps its evaluations. With
  `error_handling="continue"`, it finishes. An algorithm with the field finishes in both
  cases. This is tested for an algorithm with and one without derivatives.
- All arguments work for a dictionary with own raw problems.
- **Scaling with constraints:** For a problem with bounds, a linear and a nonlinear
  constraint, a point satisfies the original constraints exactly if the scaled point
  satisfies the converted ones, and both violate them by the same amount otherwise.
  `scipy_slsqp` finds the same solution with and without scaling, in original
  parameters. This also holds if the problem is moved as well. A probability constraint
  and a scaler without `factors` in combination with a linear constraint raise an error
  that names the constraint.
- `om.get_benchmark_problems("more_wild")` without new arguments returns the same
  problems as before.
