# 21. Information in `BenchmarkFunction` and `BenchmarkProblem`

**Needs:** nothing.

## Changes

Add `tags` and `solution` to `BenchmarkFunction`, `start_region` to `BenchmarkProblem`,
and the argument `n_start_points` to `get_benchmark_problems`, as described in the
[EP](#ep04-benchmark-function). `family` and `split` follow in
[number 27](pr-27-training-validation-test.md). Move the solutions of the Moré-Wild and
Cartis-Roberts problems to the functions. Add a file with the copyright notices of
CUTEst and BenDFO, see the section on [licenses](#ep04-existing-projects).

Start parameters and recommended numbers of parameters are not part of
`BenchmarkFunction`, because there is no single correct value for a function.

## Files

`benchmarking/benchmark_problem.py`, `benchmarking/more_wild.py`,
`benchmarking/cartis_roberts.py`, `benchmarking/get_benchmark_problems.py`.

## Background

**Default region:** We tried a box in which each parameter differs from its start value
`x` by at most `0.5 * max(abs(x), 1)`, with 20 random points for each of the 114
problems. All function values were finite, and the median value was never much lower
than at the start parameters. For 25 problems, however, it was more than 100 times
higher. In `osborne_one`, it was higher by a factor of `1e83`. These problems need their
own `start_region`:

- **Moré-Wild:** `meyer`, `chebyquad_6` to `chebyquad_11`, `osborne_one`
- **Cartis-Roberts:** `argtrig`, `bratu_2d`, `bratu_2d_t`, `cbratu_2d`, `chemrcta`,
  `chemrctb`, `drcavty1` to `drcavty3`, all six `flosp2*`, `methanb8`, `morebvne`

**Solutions:** They are currently stored once per problem. The two problems with
`LinearRankOne` have the same solution, but it is rounded differently.

## Be careful

- Start points are drawn before noise and scaling are added, and inside the bounds of
  the problem.
- The start points of a problem only depend on `seed` and the name of the problem. They
  do not change if other problems are added or excluded.
- The solution of the function is not used if a problem has its own bounds or
  constraints.

## Done when

Tests check for all problems that the function can be evaluated in the whole start
region, and that problems with the same function and number of parameters have the same
solution. The existing sets do not change without `n_start_points`.
