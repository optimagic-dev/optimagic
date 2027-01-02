# 27. Training, validation and test functions

**Needs:** [11](pr-11-benchmark-results.md) and
[21](pr-21-information-in-benchmark-function.md).

## Changes

Add `family` and `split` to `BenchmarkFunction` and `BenchmarkProblemInfo`, and the
argument `split` to `get_benchmark_problems` and `BenchmarkResults.subset`. Its default
in `get_benchmark_problems` is `"training"`, and `"all"` returns everything. Assign all
existing functions. The pull request starts with a list of families and their split for
review.

There is no function that divides a dictionary of problems. The [EP](#ep04-overfitting)
explains why.

## Files

`benchmarking/benchmark_problem.py`, `benchmarking/more_wild.py`,
`benchmarking/cartis_roberts.py`, `benchmarking/get_benchmark_problems.py`, `.tools/`
for the script that draws the split.

## Be careful

- **New functions of an existing family** get the split of this family. The script only
  draws a split for new families and never changes an existing one.
- **Only for training:** all functions in `"more_wild"`, `"cartis_roberts"`, BBOB and
  the collection of Hock and Schittkowski. The script has a list of them. All families
  that contain one of these functions belong to the training group. Until new sets are
  added, validation and test only contain likelihood functions.
- **Shares:** 50 percent training, 25 percent validation, 25 percent test, separately
  for each benchmark set. The functions that are only used for training count as well.
  If new functions are added, the script restores these shares as well as possible.
- **Nothing else is balanced.** Do not use the results of optimizers or a measure of
  difficulty for the assignment. The script draws with a fixed seed that is part of the
  repository.
- **Families in several sets:** A family is assigned once, for the first of its sets in
  the order of the table in the [EP](#ep04-proposed-sets). It counts for the shares of
  all its sets.
- **Functions derived from others** inherit family and split, for example those with
  kinks and the simulated moments of a likelihood model.
- **Merging families:** If two families turn out to be the same function or closely
  related, they become one. It gets the group that was used more openly: training before
  validation before test. Update the stored list and add an entry to `CHANGES.md`. This
  is the only way in which the split of a function changes.
- **Finding copies:** A test evaluates all functions with the same number of parameters
  at five random points inside their start regions. Two functions from different
  families whose values agree up to a constant factor or shift fail the test. This only
  finds exact copies. Related functions are found in the review of the list.
- **Default:** `BenchmarkFunction.split` is `"training"`. Own functions without a split
  are therefore training functions.
- **Empty selections:** `get_benchmark_problems` raises an error if no problem is left,
  and names the sets and the split. An example is `"more_wild"` with `split="test"`.
- **Existing calls:** `om.get_benchmark_problems("more_wild")` returns the same problems
  as before, because all of them are training functions.

## Done when

Tests check that all functions in optimagic have a split, that a family is never divided
and that the three parts of a set together are the set with `split="all"`. A stored list
makes sure that the split of a function is not changed by accident.

## Background: our experiment

[Number 29](pr-29-guide-on-developing-algorithms.md) repeats this experiment with real
algorithms.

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

## Background: more literature

The most important sources are in the EP. These are also relevant:

- **New versions of known functions are an easy test.** BBOB creates several versions of
  each function by shifting and rotating it. Methods that select an algorithm for a
  problem work well on new versions of known functions but not on new functions (summary
  in [Nikolikj, Doerr and Eftimov, 2023](https://arxiv.org/abs/2301.09524)). On
  functions that differ from the training data, none of the methods tested by
  [Cenikj et al. (2025)](https://arxiv.org/abs/2501.17663) was better than always using
  the same algorithm. Nevertheless, [LLaMEA](https://arxiv.org/abs/2405.20132), a system
  in which language models write optimizers, develops and evaluates them on the same 24
  functions.
- **Less feedback helps.** A test set can be used more often if it reveals very little
  each time ([Dwork et al., 2015](https://arxiv.org/abs/1506.02629)).
