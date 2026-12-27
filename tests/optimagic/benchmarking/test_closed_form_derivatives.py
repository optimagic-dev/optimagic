"""Test the closed form derivatives of all benchmark functions that are shipped.

Each derivative is compared to a numerical derivative at the start parameters and at a
second point, because some terms vanish at start parameters like zeros or ones.

"""

import numpy as np
import pytest

import optimagic as om
from optimagic.benchmarking.cartis_roberts import (
    CARTIS_ROBERTS_PROBLEMS,
    Argtrig,
    Artif,
    Arwhdne,
    Bdvalues,
    Bratu2d,
    Bratu3d,
    Broydn3d,
    BroydnBd,
    Cbratu2d,
    Chandheq,
    Chemrcta,
    Chemrctb,
    Drcavty,
    Eigen,
    ExtendedPowellSingular,
    Freurone,
    Hatfldg,
    Hydcar,
    Integreq,
    Luksan11,
    Luksan12,
    Luksan13,
    Luksan14,
    Luksan15,
    Luksan16,
    Luksan17,
    Luksan21,
    Luksan22,
    Morebvne,
    Msqrta,
    Oscigrne,
    Penalty1,
    Penalty2,
    Qr3d,
    Semicon2,
    Spmsqrt,
    Vardimne,
    Yatpsq1,
    Yatpsq2,
)
from optimagic.benchmarking.more_wild import MORE_WILD_PROBLEMS
from optimagic.typing import AggregationLevel

PROBLEMS = MORE_WILD_PROBLEMS | CARTIS_ROBERTS_PROBLEMS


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
    # The default step size is too small if the function value is much larger than the
    # gradient.
    numerical = om.first_derivative(
        lambda x: _sum_of_squares(problem, x),
        params,
        method="central",
        step_size=np.maximum(np.abs(params), 1) * 1e-5,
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


SMALLEST_FUNCTIONS = {
    "Luksan11": (Luksan11(), 2),
    "Luksan12": (Luksan12(), 5),
    "Luksan13": (Luksan13(), 5),
    "Luksan14": (Luksan14(), 5),
    "Luksan15": (Luksan15(), 4),
    "Luksan16": (Luksan16(), 4),
    "Luksan17": (Luksan17(), 4),
    "Luksan21": (Luksan21(), 2),
    "Luksan22": (Luksan22(), 3),
    "Morebvne": (Morebvne(), 2),
    "Oscigrne": (Oscigrne(), 2),
    "Spmsqrt": (Spmsqrt(), 10),
    "Semicon2": (Semicon2(), 1),
    "Qr3d": (Qr3d(m=2), 7),
    "Eigen": (Eigen(matrix=np.diag([1.0, 2.0])), 6),
    "ExtendedPowellSingular": (ExtendedPowellSingular(), 4),
    "Hydcar": (Hydcar(n=6, m=3, k=4), 29),
    "Argtrig": (Argtrig(), 1),
    "Artif": (Artif(), 1),
    "Arwhdne": (Arwhdne(), 2),
    "Bdvalues": (Bdvalues(), 1),
    "Bratu2d": (Bratu2d(alpha=4), 1),
    "Bratu3d": (Bratu3d(alpha=6.8), 1),
    "Broydn3d": (Broydn3d(), 2),
    "BroydnBd": (BroydnBd(), 2),
    "Cbratu2d": (Cbratu2d(), 2),
    "Chandheq": (Chandheq(), 1),
    "Chemrcta": (Chemrcta(), 4),
    "Chemrctb": (Chemrctb(), 2),
    "Drcavty": (Drcavty(r=500), 1),
    "Freurone": (Freurone(), 2),
    "Hatfldg": (Hatfldg(), 13),
    "Integreq": (Integreq(), 1),
    "Msqrta": (Msqrta(matrix=np.ones((1, 1))), 1),
    "Penalty1": (Penalty1(), 2),
    "Penalty2": (Penalty2(), 1),
    "Vardimne": (Vardimne(), 1),
    "Yatpsq1": (Yatpsq1(dim_in=1), 3),
    "Yatpsq2": (Yatpsq2(dim_in=1), 3),
}


@pytest.mark.parametrize("name", list(SMALLEST_FUNCTIONS))
def test_derivatives_with_smallest_supported_number_of_params(name):
    """The special cases at the boundary of a grid overlap in very small problems."""
    function, n_params = SMALLEST_FUNCTIONS[name]
    assert function.supports_n_params(n_params)
    assert not any(function.supports_n_params(n) for n in range(1, n_params))

    params = np.random.default_rng(0).uniform(0.5, 1.5, size=n_params)
    residuals = function.fun(params)
    jacobian_function = function.jac(AggregationLevel.LEAST_SQUARES)
    gradient_function = function.jac(AggregationLevel.SCALAR)
    assert jacobian_function is not None
    assert gradient_function is not None
    jacobian = jacobian_function(params)
    gradient = gradient_function(params)
    numerical = om.first_derivative(function.fun, params, method="central").derivative

    scale = max(1, np.abs(numerical).max())
    np.testing.assert_allclose(jacobian / scale, numerical / scale, atol=1e-5, rtol=0)
    scale = max(1, np.abs(residuals).max()) * scale
    np.testing.assert_allclose(
        gradient / scale, 2 * jacobian.T @ residuals / scale, atol=1e-12, rtol=0
    )


def test_jacobian_of_brown_almost_linear_with_params_at_zero():
    """The last row contains products of params and must not divide by zero."""
    function = MORE_WILD_PROBLEMS["brown_almost_linear"].function
    jacobian = function.jac(AggregationLevel.LEAST_SQUARES)
    assert jacobian is not None
    np.testing.assert_allclose(jacobian(np.array([0.0, 2.0, 3.0]))[-1], [6, 0, 0])
    np.testing.assert_allclose(jacobian(np.array([0.0, 2.0, 0.0]))[-1], [0, 0, 0])
