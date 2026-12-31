# 16. Save and load results

**Needs:** [11](pr-11-benchmark-results.md).

## Changes

Add `save` and `load` for both formats and document the stable format.

## Files

`benchmarking/`, one new file for the stable format.

## The stable format

A `.zip` file that is written with `zipfile` from the standard library. It contains
three JSON files and one NumPy file per result:

```
results.zip
├── format.json
├── problems.json
├── results.json
└── arrays/
    ├── 000000.npz
    └── ...
```

The JSON files have this content:

```python
class FormatFile(TypedDict):
    """format.json"""

    format_version: int
    optimagic_version: str


class ProblemsFile(TypedDict):
    """problems.json"""

    problems: dict[str, dict]
    """One entry per problem with the fields of BenchmarkProblemInfo."""


class ResultsFile(TypedDict):
    """results.json"""

    results: list[StoredResult]


class StoredResult(TypedDict):
    problem: str
    optimizer: str
    repetition: int
    end: str
    traceback: str | None

    run_info: dict
    """The fields of BenchmarkRunInfo."""

    direction: str
    solver_type: str
    n_free: int
    success: bool | None
    message: str | None

    arrays: str
    """Name of the file with the arrays of this result, for example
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

    params_distance: NotRequired[NDArray[np.float64]]
    constraint_violation: NotRequired[NDArray[np.float64]]

    params: NotRequired[NDArray[np.float64]]
    """Two dimensions, one row per evaluation. Only with store_params=True."""
```

**Rules**

- **Values in JSON:** Arrays become lists, dates become strings in ISO format. `NaN` and
  infinity are not valid JSON and become `null` and the strings `"inf"` and `"-inf"`.
- **Objects:** A difficulty, a solution or a cost model is stored as
  `{"class": "LinspaceBenchmarkScaler", "fields": {...}}`. When a file is loaded,
  classes of optimagic are created again. An unknown class, for example a scaler of a
  user, becomes a placeholder that only has the name and the fields. This is enough for
  `merge` and for all plots.
- **Loading** uses `np.load` with `allow_pickle=False`. The loaded `OptimizeResult` is
  created with the function from [number 8](pr-08-create-optimize-result.md) from the
  history. It has no `algorithm_output` and no `multistart_info`.
- **Versions:** A new optional field does not change `format_version`. Unknown fields
  are ignored when a file is loaded, so older versions of optimagic can read newer
  files. Removing or renaming a field increases `format_version`, and `load` then
  converts older files. A file with a higher `format_version` than the installed
  optimagic knows raises an error that names both versions.
- **Later pull requests** add their fields to the format, for example
  [number 12](pr-12-judging-results-and-cost-models.md), [number 13](pr-13-budgets.md),
  [number 17](pr-17-repetitions.md) and [number 37](pr-37-stopping-report.md). If one of
  them is merged first, its fields are part of this pull request.

## Be careful

- `algorithm_output` can contain objects that cannot be pickled, see
  [number 11](pr-11-benchmark-results.md).
- The stable format has to contain everything that cost models need: `task`, `batches`,
  `overhead`, `solver_type` and the number of free parameters.
- **Pickle files** contain a dictionary with the version of optimagic and the pickled
  object as bytes, so the version can be read if the object cannot.

## Done when

Plots of results that were saved and loaded are the same as before, for both formats and
all problem types. A small file in the stable format is part of the tests and has to
stay readable. A file with an additional unknown field can be loaded. Files from an
incompatible version raise a helpful error. The documentation describes the stable
format well enough to read a file without optimagic.
