"""Compare all benchmark problems with their original definitions.

The reference values were calculated from the original problem definitions in the CUTEst
collection, without using any code from optimagic. They are created by
``.tools/benchmark_references/create_reference_values.py``, which also documents the
errors in CUTEst that were corrected.

"""

import json
from pathlib import Path

import numpy as np
import pytest

from optimagic.benchmarking.cartis_roberts import CARTIS_ROBERTS_PROBLEMS
from optimagic.benchmarking.more_wild import MORE_WILD_PROBLEMS

PROBLEM_SETS = {
    "cartis_roberts": CARTIS_ROBERTS_PROBLEMS,
    "more_wild": MORE_WILD_PROBLEMS,
}

REFERENCE_VALUES = {
    name: json.loads(
        (Path(__file__).parent / "reference_values" / f"{name}.json").read_text()
    )
    for name in PROBLEM_SETS
}

ALL_PROBLEMS = [
    pytest.param(problem, REFERENCE_VALUES[set_name].get(name), id=f"{set_name}-{name}")
    for set_name, problems in PROBLEM_SETS.items()
    for name, problem in problems.items()
]


def _get_evaluation_points(start_params):
    """The same points are used in the script that creates the reference values."""
    i = np.arange(1, len(start_params) + 1)
    scale = np.maximum(1, np.abs(start_params))
    return [
        start_params + 0.1 * scale * np.sin(i),
        np.where(start_params == 0, 1, start_params) * (1 - 0.5 * np.cos(i) ** 2),
    ]


@pytest.mark.parametrize("set_name", list(PROBLEM_SETS))
def test_reference_values_exist_for_all_problems(set_name):
    assert set(REFERENCE_VALUES[set_name]) == set(PROBLEM_SETS[set_name])


@pytest.mark.parametrize("problem, reference", ALL_PROBLEMS)
def test_start_params_agree_with_original_definition(problem, reference):
    np.testing.assert_allclose(
        problem.start_params, reference["start_params"], rtol=1e-11, atol=1e-15
    )


@pytest.mark.parametrize("problem, reference", ALL_PROBLEMS)
def test_all_residuals_agree_with_original_definition(problem, reference):
    """Compare each residual, because large residuals hide errors in small ones.

    The order and the sign of the residuals do not matter.

    """
    points = [
        *_get_evaluation_points(np.array(reference["start_params"])),
        *np.array(reference["extra_points"]),
    ]
    for point, expected in zip(points, reference["residuals"], strict=True):
        residuals = np.sort(np.abs(problem.function.fun(point)))
        np.testing.assert_allclose(residuals, expected, rtol=1e-9)


@pytest.mark.parametrize("name", list(CARTIS_ROBERTS_PROBLEMS))
def test_bounds_agree_with_original_definition(name):
    problem = CARTIS_ROBERTS_PROBLEMS[name]
    reference = REFERENCE_VALUES["cartis_roberts"][name]
    bounds = problem.info["bounds"] if problem.info else None
    for side, infinity in [("lower", -np.inf), ("upper", np.inf)]:
        actual = getattr(bounds, side, None)
        expected = reference[f"{side}_bounds"]
        if expected is None:
            assert actual is None
        else:
            expected = [infinity if value is None else value for value in expected]
            np.testing.assert_array_equal(actual, expected)
