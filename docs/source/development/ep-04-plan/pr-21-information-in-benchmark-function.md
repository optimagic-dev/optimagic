# 21. Information in functions and problems

**Needs:** [34](pr-34-classes-for-benchmark-problems.md).

## Changes

As described in the EP, in the sections on [classes](#ep04-benchmark-function) and
[own problems](#ep04-own-problems):

- `version` in `BenchmarkFunction` and `start_region` in `RawProblem`
- the argument `n_start_points` of `get_benchmark_problems`
- The first argument of `get_benchmark_problems` can also be a list of names or a
  dictionary of raw problems.

`family` and `split` follow in [number 27](pr-27-training-validation-test.md). Add a
file with the copyright notices of CUTEst and BenDFO, see the section on
[licenses](#ep04-licenses). [Number 23](pr-23-general-benchmark-sets.md) adds the
notices of COCO and SciPy, and [number 30](pr-30-first-functions-in-rust.md) adds the
same file to optimagic-rust.

Start parameters and recommended numbers of parameters are not part of
`BenchmarkFunction`, because there is no single correct value for a function.

## Files

`benchmarking/benchmark_problem.py`, `benchmarking/more_wild.py`,
`benchmarking/cartis_roberts.py`, `benchmarking/get_benchmark_problems.py`.

## Background

**Start regions** are described in the [EP](#ep04-start-points).

- **Default:** a box in which each parameter differs from its start value `x` by at most
  `0.5 * max(abs(x), 1)`, cut off at the bounds.
- **Rule for smaller regions:** halve the box until the median function value of 20
  uniform points is at most 100 times the value at the start parameters, and until all
  20 values are finite. For least-squares functions, the function value is the sum of
  squares. A script does this once when a problem is added and writes the result into
  the raw problem as `start_region`. Use fixed random numbers in the script, so that it
  always gives the same regions.
- **All numbers are proposals of the maintainer and can be changed** if experiments
  during the implementation suggest it: the factor 0.5, the 20 points, the median
  (instead of the largest value) and the factor of 100. If you change one, say so in the
  pull request and update the EP.

**What we tested** (scripts `start_regions.py` and `start_regions2.py` in the notes of
the EP), with the 114 problems of `"more_wild"` and `"cartis_roberts"`:

- All function values in the default box were finite, and the median value was never
  much lower than at the start parameters.
- The default box was fine for 90 problems. These 24 needed a smaller one:
  - **Moré-Wild:** `chebyquad_6` to `chebyquad_11`, `osborne_one`. `meyer` was above the
    limit in an earlier test with other random numbers.
  - **Cartis-Roberts:** `argtrig`, `bratu_2d`, `bratu_2d_t`, `cbratu_2d`, `chemrcta`,
    `chemrctb`, `drcavty1` to `drcavty3`, all six `flosp2*`, `methanb8`, `morebvne`
- We tried a fixed list of factors instead of halving. 17 problems ended between 0.25
  and 0.01. Seven needed less: `drcavty3` 0.005, `flosp2hm` and `flosp2tm` 0.001,
  `chemrcta` 0.0005, `chemrctb` 0.0001, and `flosp2hh` and `flosp2th` even less. Halving
  always ends, because the ratio goes to one.
- **The rule of OptiProfiler** (`x0 + 0.001 * max(1, norm(x0)) * d` with a random unit
  vector `d`, five runs by default; read in its source code) changed the function value
  by less than one percent for 88 percent of the problems, and made it more than 1,000
  times worse for five. No rule that only depends on the size of the start parameters
  works for all problems.

## Be careful

- **Additional start points create new raw problems** with `dataclasses.replace`. They
  are drawn uniformly in `start_region`, independently for each parameter. Their names
  end with `_draw_` and a number that starts at two, for example
  `rosenbrock_good_start_draw_2`. A number alone would look like a part of the name, as
  in `penalty_2`. Difficulties are added afterwards, for example
  `rosenbrock_good_start_draw_2_with_noise`.
- **Global sets have no start points in their sources.**
  [Number 23](pr-23-general-benchmark-sets.md) draws one uniformly inside the bounds of
  each problem, once, and stores it. Their `start_region` is the whole region inside the
  bounds.
- **Global sets:** Each additional start point also gets its own bounds, because most
  global optimizers ignore the start point. For functions whose bounds were shrunk,
  shrink the original bounds again with new random numbers, as described in
  [number 23](pr-23-general-benchmark-sets.md). For BBOB functions, use another
  instance. The raw problem needs the original bounds for this. The solution does not
  change, except for BBOB, where it is known for every instance.
- **Constraints:** Drawn points have to satisfy all constraints that optimagic converts
  (linear, probabilities, covariances, increasing). Convert the start parameters to the
  internal parameters of optimagic, draw around them there and convert the result back.
  Points may violate nonlinear constraints, as in practice.
- **Each point has its own random numbers.** They only depend on `seed`, the name of the
  problem and the number of the point. Start points do not change if other problems are
  added or excluded, and `n_start_points=8` gives the points of `n_start_points=4` and
  four more.
- **A drawn point with a function value that is not finite is drawn again**, at most 100
  times. After that, raise an error that names the problem. This matters for problems of
  users. [Number 22](pr-22-arguments-that-add-difficulties.md) adds the same check for
  undefined regions. Derive the random numbers as described under "Seeds" in
  [number 34](pr-34-classes-for-benchmark-problems.md).
- **`start_region` is filled in like bounds and the solution**, when the raw problem is
  created, see [number 34](pr-34-classes-for-benchmark-problems.md). If it is left out,
  it is the default region from above. `dataclasses.replace` with new start parameters
  keeps the region, the bounds and the solution.
- **Names of problems are unique in optimagic**, but one problem can be part of several
  sets. If sets are combined, it is returned once.
- Every correction of a function increases its `version`. Store the function values at
  the start parameters and at one other point for each problem in a test file, together
  with the version. The test fails if a value changes and the version does not. When the
  functions move to Rust in [number 30](pr-30-first-functions-in-rust.md), the test
  moves to optimagic-rust, which then stores the version of each calculation. The class
  in optimagic keeps the version it was written for.

## Done when

- The stored start regions satisfy the rule, and the script reproduces them.
- The problems of `n_start_points=4` are the first four of `n_start_points=8` for each
  raw problem, with the same seed.
- A raw problem of a user whose function is not finite in half of the start region still
  gets its start points. One whose function is not finite anywhere but at the start
  parameters raises an error that names it.

Tests check for all problems that the function can be evaluated in the whole start
region, and that problems with the same function and number of parameters have the same
solution. A name always belongs to the same problem in all sets. A dictionary with own
raw problems works with all arguments, for scalar, least-squares and likelihood
functions. The existing sets do not change without `n_start_points`.
