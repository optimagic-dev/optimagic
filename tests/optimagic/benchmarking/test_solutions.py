"""Test the solutions of all benchmark problems that are shipped with optimagic."""

import numpy as np
import pytest

from optimagic import mark, minimize
from optimagic.benchmarking.cartis_roberts import CARTIS_ROBERTS_PROBLEMS, Drcavty
from optimagic.benchmarking.more_wild import MORE_WILD_PROBLEMS
from optimagic.typing import AggregationLevel

PROBLEMS = MORE_WILD_PROBLEMS | CARTIS_ROBERTS_PROBLEMS

# All minima that are not zero in table 2 and 3 of Cartis and Roberts (2019).
PUBLISHED_MINIMUM = {
    "linear_full_rank_good_start": 36,
    "linear_full_rank_bad_start": 36,
    "linear_rank_one_good_start": 8.380282,
    "linear_rank_one_bad_start": 8.380282,
    "linear_rank_one_zero_columns_rows_good_start": 9.880597,
    "linear_rank_one_zero_columns_rows_bad_start": 9.880597,
    "freudenstein_roth_good_start": 48.98425,
    "freudenstein_roth_bad_start": 48.98425,
    "bard_good_start": 8.214877e-3,
    "bard_bad_start": 8.214877e-3,
    "kowalik_osborne": 3.075056e-4,
    "meyer": 87.94586,
    "watson_6_good_start": 2.287670e-3,
    "watson_6_bad_start": 2.287670e-3,
    "watson_9_good_start": 1.399760e-6,
    "watson_9_bad_start": 1.399760e-6,
    "watson_12_good_start": 4.722381e-10,
    "watson_12_bad_start": 4.722381e-10,
    "jennrich_sampson": 124.3622,
    "brown_dennis_good_start": 8.582220e4,
    "brown_dennis_bad_start": 8.582220e4,
    "chebyquad_8": 3.516874e-3,
    "chebyquad_10": 4.772714e-3,
    "chebyquad_11": 2.799762e-3,
    "osborne_one": 5.464895e-5,
    "osborne_two_good_start": 4.013774e-2,
    "osborne_two_bad_start": 4.013774e-2,
    "bdqrtic_8": 10.23897,
    "bdqrtic_10": 18.28116,
    "bdqrtic_11": 22.26059,
    "bdqrtic_12": 26.27277,
    "arglale": 300,
    "arglble": 99.62547,
    "arwhdne": 27.66203,
    "bratu_2d_t": 1.853474e-5,
    "chemrctb": 1.404424e-3,
    "drcavty2": 5.449602e-3,
    "flosp2hh": 0.3333333,
    "flosp2hl": 0.3333333,
    "flosp2hm": 0.3333333,
    "freurone": 1.196458e4,
    "penalty_1": 9.025000e-9,
    "penalty_2": 0.9809377,
    "luksan12": 4292.197,
    "luksan13": 2.518886e4,
    "luksan14": 123.9235,
    "luksan15": 3.569697,
    "luksan16": 3.569697,
    "luksan17": 0.4931613,
    "luksan22": 872.9230,
}

# The published value belongs to a local minimum.
LOCAL_MINIMUM_PUBLISHED = {
    "chemrctb",
    "drcavty2",
    "freudenstein_roth_bad_start",
    "freudenstein_roth_good_start",
    "freurone",
    "luksan12",
}

# The published value belongs to a CUTEst file that contains an error.
WRONG_FUNCTION_PUBLISHED = {"luksan22", "penalty_1"}


@pytest.fixture(params=list(PROBLEMS))
def name(request):
    return request.param


def _get_solution(name):
    solution = PROBLEMS[name].solution
    assert solution is not None
    return solution


def _get_derivative(function, solver_type):
    derivative = function.jac(solver_type)
    assert derivative is not None
    return derivative


def _minimize(function, params):
    res = minimize(
        mark.least_squares(function.fun),
        params,
        algorithm="scipy_ls_trf",
        jac=mark.least_squares(
            _get_derivative(function, AggregationLevel.LEAST_SQUARES)
        ),
        algo_options={
            "convergence.ftol_rel": 1e-14,
            "convergence.gtol_rel": 1e-14,
            "stopping.maxfun": 200,
        },
    )
    return res.fun


def test_minimum_agrees_with_published_minimum(name):
    published = PUBLISHED_MINIMUM.get(name, 0)
    minimum = _get_solution(name).fun
    if name in LOCAL_MINIMUM_PUBLISHED:
        assert minimum < published
    elif name in WRONG_FUNCTION_PUBLISHED:
        assert minimum > published
    else:
        np.testing.assert_allclose(minimum, published, rtol=1e-6)


def test_minimum_is_attained_at_solution_params(name):
    problem = PROBLEMS[name]
    if _get_solution(name).params is None:
        pytest.skip("See the tests of problems without solution params below.")
    residuals = np.asarray(problem.function.fun(_get_solution(name).params))
    np.testing.assert_allclose(
        residuals @ residuals, _get_solution(name).fun, rtol=1e-6, atol=1e-12
    )


def test_gradient_is_zero_at_solution_params(name):
    problem = PROBLEMS[name]
    if _get_solution(name).params is None:
        pytest.skip("See the tests of problems without solution params below.")
    gradient = _get_derivative(problem.function, AggregationLevel.SCALAR)
    at_solution = np.abs(gradient(_get_solution(name).params)).max()
    at_start = np.abs(gradient(problem.start_params)).max()
    assert at_solution < 1e-5 * at_start


def test_optimizer_does_not_find_a_better_solution(name):
    problem = PROBLEMS[name]
    fun = _minimize(problem.function, problem.start_params)
    assert fun > _get_solution(name).fun * (1 - 1e-6) - 1e-12


# ======================================================================================
# Problems without solution params
# ======================================================================================

SOLVED_FROM_START_PARAMS = [
    "arglble",
    "cbratu_2d",
    "eigenb",
    "flosp2hh",
    "flosp2hl",
    "flosp2hm",
    "flosp2th",
    "flosp2tl",
    "flosp2tm",
    "linear_rank_one_bad_start",
    "linear_rank_one_good_start",
    "linear_rank_one_zero_columns_rows_bad_start",
    "linear_rank_one_zero_columns_rows_good_start",
    "luksan16",
    "luksan17",
    "msqrta",
    "msqrtb",
    "yatpsq_1",
    "yatpsq_2",
]

# Rounded to four digits after the decimal point and multiplied by 10,000.
# fmt: off
ROUNDED_SOLUTION_DRCAVTY3 = [
    0, 1, 1, 2, 2, 2, 2, 2, 1, 1,
    1, 2, 3, 4, 5, 6, 6, 5, 4, 2,
    1, 3, 5, 7, 8, 10, 10, 9, 7, 3,
    2, 4, 7, 9, 11, 13, 13, 13, 9, 4,
    2, 5, 8, 11, 13, 14, 15, 14, 11, 6,
    3, 6, 9, 11, 12, 13, 13, 14, 11, 5,
    4, 3, 9, 7, 6, 7, 6, 8, 6, 1,
    1, -16, 2, -7, -9, -5, -10, -2, -5, -7,
    -41, -106, -28, -38, -24, -23, -52, -20, -23, -11,
    -202, -304, -135, 42, 2, -91, -216, -72, 3, 123,
]
# fmt: on


def test_all_problems_without_solution_params_are_tested():
    without_params = {n for n in PROBLEMS if _get_solution(n).params is None}
    tested_separately = {"artif", "chemrcta", "drcavty2", "drcavty3"}
    assert without_params == set(SOLVED_FROM_START_PARAMS) | tested_separately


@pytest.mark.parametrize("name", SOLVED_FROM_START_PARAMS)
def test_minimum_is_attained_by_optimizer(name):
    problem = PROBLEMS[name]
    fun = _minimize(problem.function, problem.start_params)
    np.testing.assert_allclose(fun, _get_solution(name).fun, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize(
    "name, params",
    [
        ("artif", np.zeros(100)),
        # The solution is constant because the reaction is negligible at a temperature
        # of 5 / 54.
        ("chemrcta", np.repeat([1 / 50, 5 / 54], 50)),
    ],
)
def test_minimum_is_attained_at_known_params(name, params):
    residuals = PROBLEMS[name].function.fun(params)
    np.testing.assert_allclose(residuals, 0, atol=1e-12)


def test_minimum_of_drcavty2_is_attained():
    """Follow the solution from a low to a high Reynolds number."""
    params = _get_solution("drcavty1").params
    fun = _minimize(Drcavty(r=1000), params)
    np.testing.assert_allclose(fun, 0, atol=1e-20)


def test_minimum_of_drcavty3_is_attained():
    params = np.array(ROUNDED_SOLUTION_DRCAVTY3) / 10_000
    fun = _minimize(PROBLEMS["drcavty3"].function, params)
    np.testing.assert_allclose(fun, 0, atol=1e-20)
