"""Test all available algorithms on a simple sum of squares function.

- only minimize
- only numerical derivative, except for the Hessian, which has no numerical fallback

"""

import sys

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

from optimagic import mark
from optimagic.algorithms import (
    ALL_ALGORITHMS,
    AVAILABLE_ALGORITHMS,
    GLOBAL_ALGORITHMS,
)
from optimagic.optimization.optimize import minimize
from optimagic.parameters.bounds import Bounds

AVAILABLE_LOCAL_ALGORITHMS = [
    name
    for name, algo in AVAILABLE_ALGORITHMS.items()
    if name not in GLOBAL_ALGORITHMS and name != "bhhh"
]

AVAILABLE_BOUNDED_ALGORITHMS = [
    name
    for name, algo in AVAILABLE_ALGORITHMS.items()
    if algo.algo_info.supports_bounds
]

PRECISION_LOOKUP = {
    "scipy_trust_constr": 3,
    "iminuit_migrad": 2,
}

OPTIONS_LOOKUP = {
    # The default budget is too small to reach the required precision.
    "nevergrad_de": {"stopping_maxfun": 20_000},
    "nevergrad_meta": {"stopping_maxfun": 20_000},
    # With a time limit, the result would depend on the speed of the machine.
    "nevergrad_cmaes": {"stopping_maxtime": float("inf")},
}


@pytest.fixture
def algo(algorithm):
    return AVAILABLE_ALGORITHMS[algorithm]


def _get_options(algo):
    options = {}
    "Max time before termination"
    if hasattr(algo, "stopping_maxtime"):
        options.update({"stopping_maxtime": 1})

    "Fix seed if algorithm is stochastic"
    if hasattr(algo, "seed"):
        options.update({"seed": 12345})

    options.update(OPTIONS_LOOKUP.get(algo.name, {}))
    return options


def _get_required_decimals(algorithm, algo):
    # if algo is experimental, do not expect solution
    if algo.algo_info.experimental:
        return 0

    if algorithm in PRECISION_LOOKUP:
        return PRECISION_LOOKUP[algorithm]
    else:
        return 1 if algo.algo_info.is_global else 4


@mark.least_squares
def sos(x):
    return x


def _get_hess(algo):
    if algo.algo_info.needs_hess:
        return lambda x: 2 * np.eye(len(x))
    return None


def _get_params_and_binding_bounds(algo):
    if algo.algo_info.is_global:
        params = np.array([0.5, -0.5])
        bounds = Bounds(lower=np.array([0.25, -1]), upper=np.array([1, -0.25]))
        expected = np.array([0.25, -0.25])

    else:
        params = np.array([3, 2, -3])
        if algo.algo_info.supports_infinite_bounds:
            bounds = Bounds(
                lower=np.array([1, -np.inf, -np.inf]),
                upper=np.array([np.inf, np.inf, -1]),
            )
        else:
            bounds = Bounds(lower=np.array([1, -10, -10]), upper=np.array([10, 10, -1]))
        expected = np.array([1, 0, -1])

    return params, bounds, expected


# Tests all bounded algorithms with binding bounds
@pytest.mark.parametrize("algorithm", AVAILABLE_BOUNDED_ALGORITHMS)
def test_sum_of_squares_with_binding_bounds(algorithm, algo):
    params, bounds, expected = _get_params_and_binding_bounds(algo)
    algo_options = _get_options(algo)
    decimal = _get_required_decimals(algorithm, algo)

    res = minimize(
        fun=sos,
        params=params,
        bounds=bounds,
        algorithm=algorithm,
        hess=_get_hess(algo),
        collect_history=True,
        algo_options=algo_options,
        skip_checks=True,
    )
    assert res.success in [True, None]
    aaae(res.params, expected, decimal)


def _get_params_and_bounds_on_local(algo):
    params = np.arange(3)
    bounds = None
    expected = np.zeros(3)
    if algo.algo_info.needs_bounds:
        bounds = Bounds(lower=np.full(3, -10), upper=np.full(3, 10))
    return params, bounds, expected


# Test all local algorithms without bounds unless needed
@pytest.mark.parametrize("algorithm", AVAILABLE_LOCAL_ALGORITHMS)
def test_sum_of_squares_on_local_algorithms(algorithm, algo):
    params, bounds, expected = _get_params_and_bounds_on_local(algo)
    algo_options = _get_options(algo)
    decimal = _get_required_decimals(algorithm, algo)

    res = minimize(
        fun=sos,
        params=params,
        bounds=bounds,
        algorithm=algorithm,
        hess=_get_hess(algo),
        collect_history=True,
        algo_options=algo_options,
        skip_checks=True,
    )
    assert res.success in [True, None]
    aaae(res.params, expected, decimal)


def _get_params_and_bounds_on_global_and_bounded(algo):
    if algo.algo_info.is_global:
        params = np.array([0.35, 0.35])
        bounds = Bounds(lower=np.array([-0.2, -0.5]), upper=np.array([1, 0.5]))
        expected = np.array([0, 0])
    else:
        params = np.arange(3)
        bounds = Bounds(lower=np.full(3, -10), upper=np.full(3, 10))
        expected = np.zeros(3)
    return params, bounds, expected


skip_msg = (
    "The very slow tests of global algorithms are only run on linux which always "
    "runs much faster in continuous integration."
)


# Test all global algorithms and local algorithms with bounds
@pytest.mark.skipif(sys.platform == "win32", reason=skip_msg)
@pytest.mark.parametrize("algorithm", AVAILABLE_BOUNDED_ALGORITHMS)
def test_sum_of_squares_on_global_and_bounded_algorithms(algorithm, algo):
    params, bounds, expected = _get_params_and_bounds_on_global_and_bounded(algo)
    algo_options = _get_options(algo)
    decimal = _get_required_decimals(algorithm, algo)

    res = minimize(
        fun=sos,
        params=params,
        bounds=bounds,
        algorithm=algorithm,
        hess=_get_hess(algo),
        collect_history=True,
        algo_options=algo_options,
        skip_checks=True,
    )
    assert res.success in [True, None]
    aaae(res.params, expected, decimal)


def test_all_algorithms_can_be_instantiated_with_defaults():
    # Guards against defaults that violate their own type annotation and against
    # field annotations that pydantic cannot resolve at runtime.
    for cls in ALL_ALGORITHMS.values():
        cls()
