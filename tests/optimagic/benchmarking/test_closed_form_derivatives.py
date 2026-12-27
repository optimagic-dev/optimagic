"""Test the closed form derivatives of all benchmark functions that are shipped.

Each derivative is compared to a numerical derivative at the start parameters and at a
second point, because some terms vanish at start parameters like zeros or ones.

"""

import numpy as np
import pytest

import optimagic as om
from optimagic.benchmarking.more_wild import MORE_WILD_PROBLEMS
from optimagic.typing import AggregationLevel

PROBLEMS = MORE_WILD_PROBLEMS


def _get_start_params(problem):
    return problem.start_params.copy()


def _get_shifted_params(problem):
    rng = np.random.default_rng(1234)
    factor = 1 + rng.uniform(-0.05, 0.05, size=problem.n_params)
    shift = rng.uniform(0.005, 0.05, size=problem.n_params)
    return problem.start_params * factor + shift


POINTS = {"start_params": _get_start_params, "shifted_params": _get_shifted_params}


@pytest.fixture(params=list(PROBLEMS))
def problem(request):
    return PROBLEMS[request.param]


@pytest.fixture(params=list(POINTS))
def params(request, problem):
    return POINTS[request.param](problem)


def _sum_of_squares(problem, params):
    residuals = problem.function.fun(params)
    return residuals @ residuals


def test_jacobian_matches_numerical_derivative(problem, params):
    jacobian = problem.function.jac(AggregationLevel.LEAST_SQUARES)(params)
    numerical = om.first_derivative(
        problem.function.fun, params, method="central"
    ).derivative

    assert jacobian.dtype == np.float64
    assert jacobian.shape == (len(problem.function.fun(params)), len(params))

    # The precision of numerical derivatives depends on the scale of the residuals,
    # which can differ by many orders of magnitude within one problem.
    scale = np.abs(numerical).max(axis=1, keepdims=True)
    scale = np.maximum(scale, 1e-3 * scale.max())
    np.testing.assert_allclose(jacobian / scale, numerical / scale, atol=1e-5, rtol=0)


def test_gradient_matches_numerical_derivative(problem, params):
    gradient = problem.function.jac(AggregationLevel.SCALAR)(params)
    numerical = om.first_derivative(
        lambda x: _sum_of_squares(problem, x), params, method="central"
    ).derivative

    assert gradient.dtype == np.float64
    assert gradient.shape == params.shape

    scale = np.abs(numerical).max()
    np.testing.assert_allclose(gradient / scale, numerical / scale, atol=1e-5, rtol=0)


def test_gradient_is_consistent_with_jacobian(problem, params):
    """This is much more precise than the comparison with numerical derivatives."""
    residuals = problem.function.fun(params)
    jacobian = problem.function.jac(AggregationLevel.LEAST_SQUARES)(params)
    gradient = problem.function.jac(AggregationLevel.SCALAR)(params)

    # the size of the terms that are summed up, which determines the rounding error
    scale = 2 * (np.abs(jacobian).T @ np.abs(residuals)).max()
    np.testing.assert_allclose(
        gradient / scale, 2 * jacobian.T @ residuals / scale, atol=1e-12, rtol=0
    )


def test_derivatives_do_not_modify_params(problem, params):
    before = params.copy()
    for solver_type in (AggregationLevel.LEAST_SQUARES, AggregationLevel.SCALAR):
        problem.function.jac(solver_type)(params)
    np.testing.assert_array_equal(params, before)


def test_derivatives_are_not_available_for_likelihood_optimizers(problem):
    assert problem.function.jac(AggregationLevel.LIKELIHOOD) is None


def test_jacobian_of_brown_almost_linear_with_params_at_zero():
    """The last row contains products of params and must not divide by zero."""
    function = MORE_WILD_PROBLEMS["brown_almost_linear"].function
    jacobian = function.jac(AggregationLevel.LEAST_SQUARES)
    assert jacobian is not None
    np.testing.assert_allclose(jacobian(np.array([0.0, 2.0, 3.0]))[-1], [6, 0, 0])
    np.testing.assert_allclose(jacobian(np.array([0.0, 2.0, 0.0]))[-1], [0, 0, 0])
