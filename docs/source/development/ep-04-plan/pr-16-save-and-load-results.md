# 16. Save and load results

**Needs:** [11](pr-11-benchmark-results.md).

## Changes

Add `save` and `load` and document the file format. There is one format. The maintainer
decided against a second one with pickle on 2027-01-01, see the [EP](#ep04-results).

## Files

`benchmarking/`, one new file for the file format.

## The file format

A `.zip` file that is written with `zipfile` from the standard library:

```
results.zip
├── README.md
├── format.json
├── problems.jsonl
├── runs.jsonl
└── arrays/
    ├── 000000.npz
    └── ...
```

`problems.jsonl` and `runs.jsonl` contain one JSON object per line, without line breaks
inside an object. The files have this content:

```python
class FormatFile(TypedDict):
    """format.json"""

    format_version: int
    optimagic_version: str


class StoredProblem(TypedDict):
    """One line of problems.jsonl: the name and the fields of BenchmarkProblemInfo."""

    name: str
    ...


class StoredRun(TypedDict):
    """One line of runs.jsonl."""

    problem: str
    optimizer: str
    repetition: int
    optimizer_seed: int | None
    noise_seed: int | None
    end: str
    message: str | None
    traceback: str | None

    # the fields of BenchmarkRunInfo, not nested
    run_id: str
    date: str
    max_cost: float
    ...

    # what a History needs in addition to the arrays
    direction: str
    solver_type: str
    n_free: int

    params: list[float]
    """BenchmarkResult.params: the point at which the run ended."""

    # summary numbers, only for readers. load ignores them.
    n_evaluations: int
    best_fun: float | None
    """Lowest value of noise_free_fun among the points that violate no constraint."""

    missing: float | None
    """Share of the possible improvement that is missing at the end of the run, as in
    the scores. None if the solution is not known."""

    arrays: str
    """Name of the file with the arrays of this run, for example
    "arrays/000000.npz"."""
```

Each NumPy file is written with `np.savez_compressed` and has one entry per evaluation
in every array:

```python
class StoredArrays(TypedDict):
    fun: NDArray[np.float64]
    """NaN where only a derivative was evaluated."""

    noise_free_fun: NDArray[np.float64]
    task: NDArray[np.str_]
    batches: NDArray[np.int64]
    start_time: NDArray[np.float64]
    stop_time: NDArray[np.float64]
    overhead: NDArray[np.float64]
    constraint_time: NDArray[np.float64]

    constraint_violation: NotRequired[NDArray[np.float64]]
```

**Rules**

- **`README.md`** is written by `save` from a template in the package. It explains on
  about one page what the file is, what each of the files contains, the meaning of every
  field, how `missing` is calculated and how the arrays of one run are loaded with
  NumPy. A reader who has never seen optimagic has to be able to use the file with it.
- **Flat fields:** A line has no nested objects, except for the descriptions of
  difficulties, solutions and cost models, see below. Field names are the names of the
  Python attributes.
- **Summary numbers** are calculated by `save` with the functions that the plots use.
  `load` does not read them. A test checks that they agree with the values that are
  calculated from the loaded results.
- **Values in JSON:** Arrays become lists, dates become strings in ISO format. `NaN` and
  infinity are not valid JSON and become `null` and the strings `"inf"` and `"-inf"`.
- **Objects:** A difficulty, a solution or a cost model is stored as
  `{"class": "LinspaceBenchmarkScaler", "fields": {...}}`. When a file is loaded,
  classes of optimagic are created again. An unknown class, for example a scaler of a
  user, becomes a placeholder that only has the name and the fields. This is enough for
  `merge` and for all plots.
- **Loading** uses `np.load` with `allow_pickle=False`. The loaded `BenchmarkResult` is
  equal to the one that was saved, including its history. A test compares them.
- **The path** has to end with `.zip`. Other endings raise an error that names the
  format.
- **Versions:** A new optional field does not change `format_version`. Unknown fields
  are ignored when a file is loaded, so older versions of optimagic can read newer
  files. Removing or renaming a field increases `format_version`, and `load` then
  converts older files. A file with a higher `format_version` than the installed
  optimagic knows raises an error that names both versions.
- **Later pull requests** add their fields to the format, for example
  [number 12](pr-12-judging-results-and-cost-models.md), [number 13](pr-13-budgets.md),
  [number 17](pr-17-repetitions.md), [number 36](pr-36-multistart-in-benchmarks.md) and
  [number 37](pr-37-convergence-criteria-report.md). If one of them is merged first, its
  fields are part of this pull request.

## Background

- **The maintainer asked for a file that AI agents can read efficiently** and decided on
  2027-01-01 for this layout and against a SQLite database. The reasons are in the
  [EP](#ep04-results).
- **Sizes:** One history with 100,000 evaluations and eight values per evaluation needs
  3.4 megabytes as compressed NumPy file, 6.7 megabytes as rows of a SQLite table and 19
  megabytes as CSV. The script is `format_sizes.py` in the notes of the EP.

## Be careful

- The file has to contain everything that cost models need: `task`, `batches`,
  `overhead`, `solver_type` and the number of free parameters.
- **The parameters of evaluations are not part of a result** and therefore not part of
  the file, see [number 11](pr-11-benchmark-results.md).

## Done when

Results that were saved and loaded are equal to the original ones, and their plots are
the same, for all problem types. A small file is part of the tests and has to stay
readable. A file with an additional unknown field can be loaded. Files from an
incompatible version raise a helpful error. The documentation describes the format well
enough to read a file without optimagic.
