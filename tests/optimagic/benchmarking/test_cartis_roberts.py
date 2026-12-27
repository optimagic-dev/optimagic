import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from optimagic import mark
from optimagic.benchmarking.benchmark_problem import BenchmarkProblem
from optimagic.benchmarking.cartis_roberts import (
    CARTIS_ROBERTS_PROBLEMS,
    Bratu2d,
    Penalty1,
    get_solution_msqrta,
    get_start_points_bdvalues,
    get_start_points_msqrta,
)
from optimagic.optimization.optimize import minimize
from optimagic.parameters.bounds import Bounds
from optimagic.typing import AggregationLevel

# Sum of squared residuals at the start parameters. The values are taken from table 3 in
# Cartis and Roberts (2019), except for luksan22 and morebvne. The CUTEst definitions of
# those two problems contain an error, see the docstring of cartis_roberts.py.
START_FUN = {
    "arglale": 700,
    "arglble": 5.460944e14,
    "argtrig": 32.99641,
    "artif": 36.59115,
    "arwhdne": 495,
    "bdvalues": 1.943417e7,
    "bratu_2d": 0.1560738,
    "bratu_2d_t": 0.4521311,
    "bratu_3d": 4.888529,
    "brownale": 2.524757e5,
    "broydn_3d": 111,
    "cbratu_2d": 0.4822531,
    "broydn_bd": 2404,
    "chandheq": 6.923365,
    "chemrcta": 3.0935,
    "chemrctb": 1.446513,
    "chnrsbne": 7635.84,
    "drcavty1": 0.4513889,
    "drcavty2": 0.4513889,
    "drcavty3": 0.4513889,
    "eigena": 285,
    "eigenb": 19,
    "flosp2hh": 519,
    "flosp2hl": 519,
    "flosp2hm": 519,
    "flosp2th": 516,
    "flosp2tl": 516,
    "flosp2tm": 516,
    "freurone": 9.95565e4,
    "hatfldg": 27,
    "hydcar20": 1341.663,
    "hydcar6": 704.1073,
    "integreq": 0.5730503,
    "luksan11": 626.0640,
    "luksan12": 3.2160e4,
    "luksan13": 6.4352e4,
    "luksan14": 2.6880e4,
    "luksan15": 2.701585e4,
    "luksan16": 1.306848e4,
    "luksan17": 1.687370e6,
    "luksan21": 99.98751,
    "luksan22": 2.468886e4,
    "methanb8": 1.043105,
    "methanl8": 4345.100,
    "morebvne": 1.232925e-6,
    "msqrta": 212.7162,
    "msqrtb": 205.0846,
    "oscigrne": 6.120720e8,
    "penalty_1": 1.144806e11,
    "penalty_2": 1.591383e6,
    "powellse": 41875,
    "qr3d": 1.2,
    "qr3dbd": 1.2,
    "spmsqrt": 74.33542,
    "semicn2u": 2.025037e4,
    "semicon2": 2.025037e4,
    "vardimne": 1.310584e14,
    "watsonne": 30,
    "yatpsq_1": 2.073643e6,
    "yatpsq_2": 1.831687e5,
}


def test_start_values_are_known_for_all_problems():
    assert set(START_FUN) == set(CARTIS_ROBERTS_PROBLEMS)


@pytest.mark.parametrize("name, problem", list(CARTIS_ROBERTS_PROBLEMS.items()))
def test_cartis_roberts_function_at_start_x(name, problem):
    assert isinstance(problem, BenchmarkProblem)
    np.testing.assert_allclose(problem.start_fun, START_FUN[name], rtol=1e-6)


def test_eigenvectors_and_eigenvalues_solve_eigenb():
    """The eigendecomposition of the matrix is known in closed form."""
    k = np.arange(1, 11)
    eigenvalues = 2 - 2 * np.cos(k * np.pi / 11)
    eigenvectors = np.sqrt(2 / 11) * np.sin(np.outer(k, k) * np.pi / 11)
    params = np.concatenate([eigenvalues, eigenvectors.flatten()])
    residuals = CARTIS_ROBERTS_PROBLEMS["eigenb"].function.fun(params)
    np.testing.assert_allclose(residuals, 0, atol=1e-14)


@pytest.mark.parametrize("name, flag", [("msqrta", 1), ("msqrtb", 2)])
def test_matrix_square_root_solves_msqrt_problems(name, flag):
    params = get_solution_msqrta(10, flag).flatten()
    residuals = CARTIS_ROBERTS_PROBLEMS[name].function.fun(params)
    np.testing.assert_allclose(residuals, 0, atol=1e-14)


def test_penalty_1_has_known_minimum():
    """More, Garbow and Hillstrom (1981) report a minimum of 7.08765e-5 for n = 10."""
    function = Penalty1()
    res = minimize(
        mark.least_squares(function.fun),
        np.arange(1, 11, dtype=np.float64),
        algorithm="scipy_ls_lm",
    )
    np.testing.assert_allclose(res.fun, 7.08765e-5, rtol=1e-5)


@pytest.mark.parametrize("name, problem", list(CARTIS_ROBERTS_PROBLEMS.items()))
def test_cartis_roberts_function_is_least_squares_function(name, problem):  # noqa: ARG001
    """Ported from #723, where functions defined via partial were scalar functions."""
    assert problem.function.problem_type == AggregationLevel.LEAST_SQUARES
    assert problem.function.fun(problem.start_params).ndim == 1


def test_problems_with_the_same_function_and_parameters_have_equal_functions():
    problems = CARTIS_ROBERTS_PROBLEMS
    assert problems["methanb8"].function == problems["methanl8"].function
    assert problems["flosp2hh"].function != problems["flosp2hl"].function
    assert hash(problems["flosp2hh"].function) == hash(problems["flosp2hh"].function)


def test_bounds_of_original_problems_are_only_stored_in_info():
    with_bounds = {
        name for name, problem in CARTIS_ROBERTS_PROBLEMS.items() if problem.info
    }
    assert with_bounds == {
        "chandheq",
        "chemrcta",
        "chemrctb",
        "eigena",
        "qr3d",
        "qr3dbd",
        "semicon2",
    }
    for name in with_bounds:
        problem = CARTIS_ROBERTS_PROBLEMS[name]
        bounds = problem.info["bounds"]
        assert isinstance(bounds, Bounds)
        assert bounds.lower.shape == (problem.n_params,)
        assert (problem.start_params >= bounds.lower).all()
        assert problem.bounds is None


@pytest.mark.parametrize("name, problem", list(CARTIS_ROBERTS_PROBLEMS.items()))
def test_differentiability_and_convexity_are_known(name, problem):  # noqa: ARG001
    # Watson and BrownAlmostLinear are defined in the More-Wild set.
    assert problem.function.differentiable is not None
    if type(problem.function).__module__.endswith("cartis_roberts"):
        assert problem.function.convex is not None
    if problem.function.convex:
        assert problem.function.multimodal is False


def _get_points_for_curvature(problem):
    """Get different types of points, because each function is nonconvex elsewhere."""
    n_params = problem.n_params
    normal = np.random.default_rng(0).normal(size=n_params)
    alternating = np.where(np.arange(n_params) % 2, 1.0, -1.0)
    return [
        problem.start_params,
        problem.start_params + 0.1 * normal,
        problem.start_params + normal,
        problem.start_params + 3 * normal,
        np.linspace(5, 0, n_params),
        np.full(n_params, 1e-3),
        np.full(n_params, 0.5),
        np.full(n_params, -3.0),
        10 * alternating,
        200 * normal,
    ]


def _calculate_smallest_relative_curvature(gradient, x):
    """Calculate the smallest divided by the largest absolute eigenvalue of the hessian.

    The hessian is calculated by numerically differentiating the gradient.

    """
    steps = 1e-5 * np.maximum(np.abs(x), 0.1)
    with np.errstate(all="ignore"):
        columns = [
            (gradient(x + step) - gradient(x - step)) / (2 * step.max())
            for step in np.diag(steps)
        ]
    hessian = np.array(columns)
    if not np.isfinite(hessian).all():
        return np.nan
    eigenvalues = np.linalg.eigvalsh((hessian + hessian.T) / 2)
    return eigenvalues[0] / np.abs(eigenvalues).max()


def _group_problems_by_function_class():
    groups = {}
    for problem in CARTIS_ROBERTS_PROBLEMS.values():
        if problem.function.convex is not None:
            groups.setdefault(type(problem.function), []).append(problem)
    return groups


PROBLEMS_BY_CLASS = _group_problems_by_function_class()


@pytest.mark.parametrize("cls", PROBLEMS_BY_CLASS, ids=lambda cls: cls.__name__)
def test_convexity_agrees_with_curvature(cls):
    """A function is nonconvex if the curvature is negative at any point."""
    curvatures = []
    for problem in PROBLEMS_BY_CLASS[cls]:
        gradient = problem.function.jac(AggregationLevel.SCALAR)
        curvatures += [
            _calculate_smallest_relative_curvature(gradient, x)
            for x in _get_points_for_curvature(problem)
        ]
    if cls.convex:
        assert np.nanmin(curvatures) > -1e-7
    else:
        assert np.nanmin(curvatures) < -1e-5


@pytest.mark.parametrize("name, problem", list(CARTIS_ROBERTS_PROBLEMS.items()))
def test_supported_numbers_of_params_can_be_evaluated(name, problem):  # noqa: ARG001
    function = problem.function
    supported = [n for n in range(1, 131) if function.supports_n_params(n)]
    assert problem.n_params in supported
    for n_params in supported:
        params = np.random.default_rng(0).uniform(0.5, 1.5, size=n_params)
        assert np.isfinite(function.fun(params)).all()


def test_problem_with_unsupported_number_of_params_raises():
    with pytest.raises(ValueError, match="Bratu2d does not support 63 parameters"):
        BenchmarkProblem(function=Bratu2d(alpha=4), start_params=np.zeros(63))


def test_get_start_points_bdvalues():
    expected = np.array([-0.1389, -0.2222, -0.2500, -0.2222, -0.1389])
    result = get_start_points_bdvalues(5)
    assert_array_almost_equal(expected, result, decimal=4)


def test_get_start_points_msqrta():
    matlab_mat = np.array(
        [
            [0.8415, -0.7568, 0.4121, -0.2879, -0.1324],
            [-0.9918, -0.9538, 0.9200, -0.6299, -0.5064],
            [0.9988, -0.4910, -0.6020, 0.9395, -0.9301],
            [-0.9992, -0.0265, -0.4041, 0.2794, -0.8509],
            [0.9235, 0.1935, 0.9365, -0.8860, 0.1760],
        ]
    )
    expected = 0.2 * matlab_mat.flatten()
    result = get_start_points_msqrta(5)
    assert_array_almost_equal(result, expected, decimal=4)
