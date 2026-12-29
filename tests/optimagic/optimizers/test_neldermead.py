import numpy as np
import pytest

import optimagic as om
from optimagic.optimizers.neldermead import (
    _gao_han,
    _init_algo_params,
    _init_simplex,
    _nash,
    _pfeffer,
    _varadhan_borchers,
    neldermead_parallel,
)


# function to test
def sphere(x, *args, **kwargs):  # noqa: ARG001
    return (x**2).sum()


# unit tests
def test_init_algo_params():
    # test setting
    j = 2
    adaptive = True

    # outcome
    result = _init_algo_params(adaptive, j)

    # expected outcome
    expected = (1, 2, 0.5, 0.5)

    assert result == expected


def test_init_simplex():
    # test setting
    x = np.array([1, 2, 3])

    # outcome
    result = _init_simplex(x)

    # expected outcome
    expected = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]])

    assert (result == expected).all()


def test_pfeffer():
    # test setting
    x = np.array([1, 0, 1])

    # outcome
    result = _pfeffer(x)

    # expected outcome
    expected = np.array([[1, 0, 1], [1.05, 0, 1], [1, 0.00025, 1], [1, 0, 1.05]])

    assert (result == expected).all()


def test_nash():
    # test setting
    x = np.array([1, 0, 1])

    # outcome
    result = _nash(x)

    # expected outcome
    expected = np.array([[1, 0, 1], [1.1, 0, 1], [1, 0.1, 1], [1, 0, 1.1]])

    assert (result == expected).all()


def test_gao_han():
    # test setting
    x = np.array([1, 0, 1])

    # outcome
    result = _gao_han(x)

    # expected outcome
    expected = np.array([[0.66667, -0.33333, 0.66667], [2, 0, 1], [1, 1, 1], [1, 0, 2]])

    np.testing.assert_allclose(result, expected, atol=1e-3)


def test_varadhan_borchers():
    # test setting
    x = np.array([1, 0, 1])

    # outcome
    result = _varadhan_borchers(x)

    # expected outcome
    expected = np.array(
        [
            [1, 0, 1],
            [2.3333, 0.3333, 1.3333],
            [1.3333, 1.3333, 1.3333],
            [1.3333, 0.3333, 2.3333],
        ]
    )

    np.testing.assert_allclose(result, expected, atol=1e-3)


# general parameter test
test_cases = [
    {},
    {"adaptive": False},
    {"init_simplex_method": "nash"},
    {"init_simplex_method": "pfeffer"},
    {"init_simplex_method": "varadhan_borchers"},
]


@pytest.mark.parametrize("algo_options", test_cases)
def test_neldermead_correct_algo_options(algo_options):
    res = neldermead_parallel(
        criterion=sphere,
        x=np.array([1, -5, 3]),
        **algo_options,
    )
    np.testing.assert_allclose(res["solution_x"], np.zeros(3), atol=5e-4)


# test if maximum number of iterations works
def test_fides_stop_after_one_iteration():
    res = neldermead_parallel(
        criterion=sphere,
        x=np.array([1, -5, 3]),
        stopping_maxiter=1,
    )
    assert not res["success"]
    assert res["n_iterations"] == 1


@pytest.mark.parametrize("n_cores", [1, 2])
def test_neldermead_parallel_collects_history(n_cores):
    result = om.minimize(
        lambda x: x @ x,
        np.array([1.0, -5.0, 3.0]),
        algorithm="neldermead_parallel",
        algo_options={"n_cores": n_cores, "stopping_maxiter": 3},
    )
    history = result.history
    assert history is not None
    assert len(history.fun) > 4
    np.testing.assert_allclose(history.fun, [sphere(x) for x in history.params])
    assert len(om.criterion_plot(result).data) > 0


def test_neldermead_parallel_history_uses_custom_batch_evaluator():
    batch_lengths = []

    def custom_batch_evaluator(func, arguments, *, n_cores, **kwargs):
        batch_lengths.append(len(arguments))
        return [func(x) for x in arguments]

    result = om.minimize(
        lambda x: x @ x,
        np.array([1.0, -5.0, 3.0]),
        algorithm="neldermead_parallel",
        algo_options={
            "n_cores": 2,
            "stopping_maxiter": 3,
            "batch_evaluator": custom_batch_evaluator,
        },
    )
    assert result.history is not None
    assert batch_lengths[0] == 4
    assert sum(batch_lengths) == len(result.history.fun)


def test_neldermead_parallel_run_benchmark():
    problems = om.get_benchmark_problems("example")
    name = "helical_valley_good_start"
    results = om.run_benchmark(
        problems={name: problems[name]},
        optimize_options={
            "parallel": {
                "algorithm": "neldermead_parallel",
                "algo_options": {"n_cores": 2},
            }
        },
        max_criterion_evaluations=3,
        error_handling="raise",
    )
    result = results[name, "parallel"]
    assert len(result["criterion_history"]) > 0
    assert len(result["criterion_history"]) == len(result["params_history"])


def test_neldermead_parallel_records_shrink_evaluations():
    # A constant objective makes both contraction attempts fail, so the
    # initial four points, two reflections, two contractions and four shrunk
    # points must all be present in the history.
    result = om.minimize(
        lambda x: 1.0,  # noqa: ARG005
        np.array([1.0, -5.0, 3.0]),
        algorithm="neldermead_parallel",
        algo_options={"n_cores": 2, "stopping_maxiter": 1},
    )
    assert result.history is not None
    np.testing.assert_array_equal(result.history.fun, np.ones(12))
