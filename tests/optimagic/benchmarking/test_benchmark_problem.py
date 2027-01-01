from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

import optimagic as om
from optimagic.benchmarking.benchmark_problem import (
    BenchmarkFunction,
    BenchmarkProblem,
    BenchmarkSolution,
    aggregate_function_value,
)
from optimagic.benchmarking.noise import AdditiveBenchmarkNoise
from optimagic.benchmarking.scaling import BenchmarkScaler, LinspaceBenchmarkScaler
from optimagic.shared.process_user_function import infer_aggregation_level
from optimagic.typing import AggregationLevel

SCALAR = AggregationLevel.SCALAR
LEAST_SQUARES = AggregationLevel.LEAST_SQUARES
LIKELIHOOD = AggregationLevel.LIKELIHOOD

# ======================================================================================
# Benchmark functions used in the tests
# ======================================================================================


class Sphere(BenchmarkFunction):
    differentiable = True
    convex = True
    multimodal = False

    def fun(self, x):
        return _sphere(x)

    def jac(self, solver_type):
        return _sphere_gradient if solver_type == SCALAR else None


def _sphere(x):
    return float(x @ x)


def _sphere_gradient(x):
    return 2 * x


@om.mark.least_squares
@dataclass(frozen=True)
class ShiftedResiduals(BenchmarkFunction):
    shift: float = 1.0

    min_n_params = 2
    max_n_params = 4

    def fun(self, x):
        return _shifted_residuals(x, shift=self.shift)

    def jac(self, solver_type):
        if solver_type == LEAST_SQUARES:
            return _shifted_residuals_jac
        if solver_type == SCALAR:
            return partial(_shifted_residuals_gradient, shift=self.shift)
        return None


def _shifted_residuals(x, shift):
    return np.append(x - shift, x[0] * x[1])


def _shifted_residuals_jac(x):
    last_row = np.zeros(len(x))
    last_row[0] = x[1]
    last_row[1] = x[0]
    return np.vstack([np.eye(len(x)), last_row])


def _shifted_residuals_gradient(x, shift):
    return 2 * _shifted_residuals_jac(x).T @ _shifted_residuals(x, shift=shift)


@om.mark.likelihood
class Contributions(BenchmarkFunction):
    def fun(self, x):
        return _contributions(x)

    def jac(self, solver_type):
        return _contributions_jac if solver_type == LIKELIHOOD else None


def _contributions(x):
    return np.array([x[0] ** 2, x[1] ** 2 + x[0], 3.0])


def _contributions_jac(x):
    return np.array([[2 * x[0], 0.0], [1.0, 2 * x[1]], [0.0, 0.0]])


class EvenSphere(BenchmarkFunction):
    def fun(self, x):
        return _sphere(x)

    def supports_n_params(self, n_params):
        return n_params % 2 == 0


class LogSum(BenchmarkFunction):
    def fun(self, x):
        return _log_sum(x)

    def bounds(self, n_params):
        return om.Bounds(lower=np.zeros(n_params))


def _log_sum(x):
    return float(np.log(x).sum() + x @ x)


class ConstrainedSphere(BenchmarkFunction):
    def fun(self, x):
        return _sphere(x)

    def constraints(self, n_params):  # noqa: ARG002
        return [om.NonlinearConstraint(func=_sum_is_one, value=1.0)]


def _sum_is_one(x):
    return x.sum()


ALL_FUNCTIONS = [Sphere(), ShiftedResiduals(), Contributions()]


# ======================================================================================
# BenchmarkFunction
# ======================================================================================


def test_problem_type_is_read_from_mark_of_class():
    assert Sphere().problem_type == SCALAR
    assert ShiftedResiduals().problem_type == LEAST_SQUARES
    assert Contributions().problem_type == LIKELIHOOD


def test_mark_keeps_the_class():
    assert isinstance(ShiftedResiduals, type)
    assert ShiftedResiduals(shift=2.0) == ShiftedResiduals(shift=2.0)


def test_mark_is_inherited_by_subclasses():
    class Child(ShiftedResiduals):
        def fun(self, x):
            return x - self.shift

    assert Child().problem_type == LEAST_SQUARES


def test_mark_of_subclass_overrides_mark_of_parent():
    @om.mark.scalar
    class Child(ShiftedResiduals):
        def fun(self, x):
            return float((x - self.shift) @ (x - self.shift))

    assert Child().problem_type == SCALAR
    assert ShiftedResiduals().problem_type == LEAST_SQUARES


def test_mark_on_fun_is_not_used():
    class MarkedMethod(BenchmarkFunction):
        @om.mark.least_squares
        def fun(self, x):
            return x - 1

    assert MarkedMethod().problem_type == SCALAR


def test_default_properties_are_unknown():
    function = Contributions()
    assert function.differentiable is None
    assert function.convex is None
    assert function.multimodal is None
    assert function.min_n_params == 1
    assert function.max_n_params is None
    assert function.bounds(3) is None
    assert function.constraints(3) == []


def test_properties_can_be_set_in_subclasses():
    assert Sphere().differentiable is True
    assert Sphere().convex is True
    assert Sphere().multimodal is False


def test_jac_is_none_by_default():
    function = EvenSphere()
    assert not function.has_jac
    for solver_type in AggregationLevel:
        assert function.jac(solver_type) is None


def test_has_jac():
    assert Sphere().has_jac
    assert ShiftedResiduals().has_jac
    assert Contributions().has_jac


@pytest.mark.parametrize(
    "function, solver_type, expected",
    [
        (Sphere(), SCALAR, True),
        (Sphere(), LEAST_SQUARES, False),
        (Sphere(), LIKELIHOOD, False),
        (ShiftedResiduals(), SCALAR, True),
        (ShiftedResiduals(), LEAST_SQUARES, True),
        (ShiftedResiduals(), LIKELIHOOD, False),
        (Contributions(), SCALAR, False),
        (Contributions(), LIKELIHOOD, True),
    ],
)
def test_jac_returns_a_function_or_none_for_each_solver_type(
    function, solver_type, expected
):
    derivative = function.jac(solver_type)
    assert (derivative is not None) == expected
    if expected:
        assert callable(derivative)


def test_supports_n_params_without_limits():
    assert Sphere().supports_n_params(1)
    assert Sphere().supports_n_params(10_000)
    assert not Sphere().supports_n_params(0)


def test_supports_n_params_with_limits():
    function = ShiftedResiduals()
    assert not function.supports_n_params(1)
    assert function.supports_n_params(2)
    assert function.supports_n_params(4)
    assert not function.supports_n_params(5)


def test_supports_n_params_can_be_overridden():
    assert EvenSphere().supports_n_params(4)
    assert not EvenSphere().supports_n_params(3)


@pytest.mark.parametrize(
    "value, problem_type, expected",
    [
        (3.0, SCALAR, 3.0),
        (np.array([3.0]), SCALAR, 3.0),
        (np.array([1.0, 2.0]), LEAST_SQUARES, 5.0),
        (np.array([1.0, 2.0]), LIKELIHOOD, 3.0),
    ],
)
def test_aggregate_function_value(value, problem_type, expected):
    got = aggregate_function_value(value, problem_type=problem_type)
    assert isinstance(got, float)
    assert got == expected


def test_function_that_returns_residuals_without_mark_raises():
    class ForgottenMark(BenchmarkFunction):
        def fun(self, x):
            return x - 1

    problem = BenchmarkProblem(function=ForgottenMark(), start_params=np.zeros(3))
    with pytest.raises(ValueError, match=r"mark the benchmark function class"):
        problem.start_fun  # noqa: B018


# ======================================================================================
# BenchmarkProblem: construction
# ======================================================================================


def test_benchmark_problem_defaults():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(3))
    assert problem.n_params == 3
    assert problem.solution is None
    assert problem.bounds is None
    assert problem.constraints == ()
    assert problem.noise is None
    assert problem.scaler is None
    assert problem.seed is None
    assert problem.info == {}


def test_number_of_params_is_fixed_by_start_params():
    function = Sphere()
    assert BenchmarkProblem(function, np.ones(2)).n_params == 2
    assert BenchmarkProblem(function, np.ones(100)).n_params == 100


def test_start_params_are_converted_and_copied():
    start = [1, 2, 3]
    problem = BenchmarkProblem(
        function=Sphere(),
        start_params=start,  # ty: ignore[invalid-argument-type]
    )
    assert isinstance(problem.start_params, np.ndarray)
    assert problem.start_params.dtype == np.float64

    arr = np.ones(3)
    problem = BenchmarkProblem(function=Sphere(), start_params=arr)
    arr[0] = 100
    aaae(problem.start_params, np.ones(3))


def test_arrays_of_problems_and_solutions_are_read_only():
    solution = BenchmarkSolution(fun=0, params=[0, 0, 0])  # ty: ignore[invalid-argument-type]
    assert isinstance(solution.fun, float)
    assert isinstance(solution.params, np.ndarray)
    with pytest.raises(ValueError, match="read-only"):
        solution.params[0] = 1

    problem = BenchmarkProblem(
        function=Sphere(), start_params=np.ones(3), solution=solution
    )
    with pytest.raises(ValueError, match="read-only"):
        problem.start_params[0] = 100

    scaled = problem.with_scaling(LinspaceBenchmarkScaler())
    with pytest.raises(ValueError, match="read-only"):
        scaled.start_params[0] = 100


def test_invalid_function_raises():
    with pytest.raises(TypeError, match="function must be an instance"):
        BenchmarkProblem(
            function=lambda x: x @ x,  # ty: ignore[invalid-argument-type]
            start_params=np.ones(3),
        )


def test_start_params_with_two_dimensions_raise():
    with pytest.raises(ValueError, match="one-dimensional array"):
        BenchmarkProblem(function=Sphere(), start_params=np.ones((2, 2)))


@pytest.mark.parametrize("function", [ShiftedResiduals(), EvenSphere()])
def test_unsupported_number_of_params_raises(function):
    with pytest.raises(ValueError, match="does not support 5 parameters"):
        BenchmarkProblem(function=function, start_params=np.ones(5))


def test_solution_with_wrong_number_of_params_raises():
    with pytest.raises(ValueError, match="The solution has params of shape"):
        BenchmarkProblem(
            function=Sphere(),
            start_params=np.ones(3),
            solution=BenchmarkSolution(fun=0.0, params=np.zeros(2)),
        )


# ======================================================================================
# BenchmarkProblem: bounds and constraints
# ======================================================================================


def test_bounds_default_to_bounds_of_function():
    problem = BenchmarkProblem(function=LogSum(), start_params=np.ones(3))
    assert isinstance(problem.bounds, om.Bounds)
    aaae(np.asarray(problem.bounds.lower), np.zeros(3))
    assert problem.bounds.upper is None


def test_bounds_can_be_tighter_than_bounds_of_function():
    bounds = om.Bounds(lower=np.full(3, 0.5), upper=np.full(3, 2.0))
    problem = BenchmarkProblem(
        function=LogSum(), start_params=np.ones(3), bounds=bounds
    )
    assert problem.bounds is bounds


def test_bounds_wider_than_bounds_of_function_raise():
    with pytest.raises(ValueError, match="must not be wider"):
        BenchmarkProblem(
            function=LogSum(),
            start_params=np.ones(3),
            bounds=om.Bounds(lower=np.full(3, -1.0)),
        )


def test_bounds_with_wrong_shape_raise():
    with pytest.raises(ValueError, match="Bounds must have shape"):
        BenchmarkProblem(
            function=Sphere(),
            start_params=np.ones(3),
            bounds=om.Bounds(lower=np.zeros(2)),
        )


def test_bounds_with_wrong_type_raise():
    with pytest.raises(TypeError, match="bounds must be an instance"):
        BenchmarkProblem(
            function=Sphere(),
            start_params=np.ones(3),
            bounds=[(0, 1)] * 3,  # ty: ignore[invalid-argument-type]
        )


def test_has_bounds():
    unbounded = BenchmarkProblem(function=Sphere(), start_params=np.ones(3))
    assert not unbounded.has_bounds

    infinite = BenchmarkProblem(
        function=Sphere(),
        start_params=np.ones(3),
        bounds=om.Bounds(lower=np.full(3, -np.inf)),
    )
    assert not infinite.has_bounds

    from_function = BenchmarkProblem(function=LogSum(), start_params=np.ones(3))
    assert from_function.has_bounds

    one_bound = BenchmarkProblem(
        function=Sphere(),
        start_params=np.ones(3),
        bounds=om.Bounds(upper=np.array([np.inf, 5.0, np.inf])),
    )
    assert one_bound.has_bounds


def test_constraints_default_to_constraints_of_function():
    problem = BenchmarkProblem(function=ConstrainedSphere(), start_params=np.ones(3))
    assert isinstance(problem.constraints, tuple)
    assert len(problem.constraints) == 1
    assert isinstance(problem.constraints[0], om.NonlinearConstraint)
    assert problem.has_nonlinear_constraints


def test_constraints_can_be_set_on_the_problem():
    constraint = om.LinearConstraint(weights=np.ones(3), value=1.0)
    problem = BenchmarkProblem(
        function=Sphere(), start_params=np.ones(3), constraints=[constraint]
    )
    assert problem.constraints == (constraint,)
    assert not problem.has_nonlinear_constraints


def test_problem_without_constraints_has_no_nonlinear_constraints():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(3))
    assert not problem.has_nonlinear_constraints


def test_invalid_constraints_raise():
    with pytest.raises(TypeError, match="constraints must be optimagic constraints"):
        BenchmarkProblem(
            function=Sphere(),
            start_params=np.ones(3),
            constraints=[{"type": "fixed"}],  # ty: ignore[invalid-argument-type]
        )


def test_scaling_a_problem_with_constraints_raises():
    problem = BenchmarkProblem(function=ConstrainedSphere(), start_params=np.ones(3))
    with pytest.raises(NotImplementedError, match="constraints is not supported"):
        problem.with_scaling(LinspaceBenchmarkScaler())


def test_noise_keeps_constraints():
    problem = BenchmarkProblem(function=ConstrainedSphere(), start_params=np.ones(3))
    noisy = problem.with_noise(AdditiveBenchmarkNoise())
    assert noisy.constraints == problem.constraints


# ======================================================================================
# BenchmarkProblem: functions
# ======================================================================================


@pytest.mark.parametrize("function", ALL_FUNCTIONS)
def test_fun_is_marked_with_problem_type(function):
    problem = BenchmarkProblem(function=function, start_params=np.ones(2))
    assert infer_aggregation_level(problem.fun) == function.problem_type
    assert infer_aggregation_level(problem.noise_free_fun) == function.problem_type


@pytest.mark.parametrize("function", ALL_FUNCTIONS)
def test_fun_without_noise_and_scaling_is_the_benchmark_function(function):
    x = np.array([0.5, -2.0])
    problem = BenchmarkProblem(function=function, start_params=np.ones(2))
    aaae(problem.fun(x), function.fun(x))
    aaae(problem.noise_free_fun(x), function.fun(x))


def test_start_fun():
    scalar = BenchmarkProblem(function=Sphere(), start_params=np.array([1.0, 2.0]))
    assert scalar.start_fun == 5.0

    least_squares = BenchmarkProblem(ShiftedResiduals(), np.array([2.0, 3.0]))
    assert least_squares.start_fun == 1.0 + 4.0 + 36.0

    likelihood = BenchmarkProblem(Contributions(), np.array([2.0, 3.0]))
    assert likelihood.start_fun == 4.0 + 11.0 + 3.0


def test_noisy_fun_differs_between_evaluations():
    problem = BenchmarkProblem(
        function=ShiftedResiduals(),
        start_params=np.ones(2),
        noise=AdditiveBenchmarkNoise(std=0.1),
        seed=0,
    )
    fun = problem.fun
    first = fun(problem.start_params)
    second = fun(problem.start_params)
    assert not np.allclose(first, second)
    assert not np.allclose(first, problem.noise_free_fun(problem.start_params))


def test_noise_restarts_from_seed_for_each_new_fun():
    problem = BenchmarkProblem(
        function=Sphere(),
        start_params=np.ones(2),
        noise=AdditiveBenchmarkNoise(std=0.1),
        seed=3,
    )
    assert problem.fun(problem.start_params) == problem.fun(problem.start_params)


def test_noise_without_seed_differs_for_each_new_fun():
    problem = BenchmarkProblem(
        function=Sphere(),
        start_params=np.ones(2),
        noise=AdditiveBenchmarkNoise(std=0.1),
    )
    assert problem.fun(problem.start_params) != problem.fun(problem.start_params)


def test_start_fun_ignores_noise():
    problem = BenchmarkProblem(
        function=Sphere(),
        start_params=np.array([1.0, 2.0]),
        noise=AdditiveBenchmarkNoise(std=10),
    )
    assert problem.start_fun == 5.0


# ======================================================================================
# BenchmarkProblem: with_noise and with_scaling
# ======================================================================================


def test_with_noise():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    noise = AdditiveBenchmarkNoise(std=0.5)
    noisy = problem.with_noise(noise, seed=4)

    assert noisy.noise is noise
    assert noisy.seed == 4
    assert problem.noise is None

    without_noise = noisy.with_noise(None)
    assert without_noise.noise is None
    assert without_noise.seed is None


def test_with_noise_with_invalid_type_raises():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    with pytest.raises(TypeError, match="noise must be an instance"):
        problem.with_noise(True)  # ty: ignore[invalid-argument-type]


def test_with_scaling():
    scaler = LinspaceBenchmarkScaler(min_scale=2, max_scale=4)
    problem = BenchmarkProblem(
        function=LogSum(),
        start_params=np.array([1.0, 2.0, 3.0]),
        solution=BenchmarkSolution(fun=-1.0, params=np.array([0.5, 0.5, 0.5])),
        bounds=om.Bounds(lower=np.full(3, 0.1), upper=np.full(3, 10.0)),
    )
    scaled = problem.with_scaling(scaler)

    assert scaled.scaler is scaler
    aaae(scaled.start_params, np.array([2.0, 6.0, 12.0]))
    assert scaled.solution is not None
    assert scaled.bounds is not None
    aaae(np.asarray(scaled.solution.params), np.array([1.0, 1.5, 2.0]))
    assert scaled.solution.fun == -1.0
    aaae(np.asarray(scaled.bounds.lower), np.array([0.2, 0.3, 0.4]))
    aaae(np.asarray(scaled.bounds.upper), np.array([20.0, 30.0, 40.0]))

    # the original problem is not changed
    assert problem.scaler is None
    aaae(problem.start_params, np.array([1.0, 2.0, 3.0]))


def test_scaling_does_not_change_function_values():
    """Ported from #723, where the noise free function ignored the scaling."""
    problem = BenchmarkProblem(
        function=ShiftedResiduals(),
        start_params=np.array([1.0, 2.0, 3.0]),
        noise=AdditiveBenchmarkNoise(),
    )
    scaled = problem.with_scaling(LinspaceBenchmarkScaler())

    assert np.allclose(scaled.start_fun, problem.start_fun)
    aaae(
        scaled.noise_free_fun(scaled.start_params),
        problem.noise_free_fun(problem.start_params),
    )


def test_scaling_of_default_bounds():
    scaler = LinspaceBenchmarkScaler(min_scale=2, max_scale=4)
    problem = BenchmarkProblem(function=LogSum(), start_params=np.ones(3))
    scaled = problem.with_scaling(scaler)
    assert scaled.bounds is not None
    aaae(np.asarray(scaled.bounds.lower), np.zeros(3))

    # bounds that are valid in the scaled space but not in the original space
    with pytest.raises(ValueError, match="must not be wider"):
        BenchmarkProblem(
            function=LogSum(),
            start_params=np.ones(3),
            bounds=om.Bounds(lower=np.full(3, -1.0)),
            scaler=scaler,
        )


def test_scaling_twice_raises():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    scaled = problem.with_scaling(LinspaceBenchmarkScaler())
    with pytest.raises(ValueError, match="The problem is already scaled"):
        scaled.with_scaling(LinspaceBenchmarkScaler())


def test_with_scaling_with_invalid_type_raises():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    with pytest.raises(TypeError, match="scaler must be an instance"):
        problem.with_scaling(True)  # ty: ignore[invalid-argument-type]


# ======================================================================================
# BenchmarkProblem: derivatives
# ======================================================================================


def _evaluate_for_solver_type(function, x, solver_type):
    """Evaluate a benchmark function as an optimizer of solver_type sees it."""
    raw = function.fun(x)
    if solver_type == function.problem_type:
        return raw
    return aggregate_function_value(raw, function.problem_type)


@pytest.mark.parametrize(
    "function, solver_type",
    [
        (Sphere(), SCALAR),
        (ShiftedResiduals(), SCALAR),
        (ShiftedResiduals(), LEAST_SQUARES),
        (Contributions(), LIKELIHOOD),
    ],
)
def test_jac_of_problem_matches_numerical_derivative(function, solver_type):
    x = np.array([0.7, -1.3])
    problem = BenchmarkProblem(function=function, start_params=np.ones(2))

    derivative = problem.jac(solver_type)
    assert derivative is not None
    assert infer_aggregation_level(derivative) == solver_type

    expected = om.first_derivative(
        lambda x: _evaluate_for_solver_type(function, x, solver_type), x
    ).derivative
    aaae(derivative(x), expected, decimal=5)


def test_jac_of_problem_is_none_without_derivative_for_solver_type():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    assert problem.jac(LEAST_SQUARES) is None

    problem = BenchmarkProblem(function=EvenSphere(), start_params=np.ones(2))
    assert problem.jac(SCALAR) is None


def test_jac_of_problem_is_none_with_noise():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    assert problem.jac(SCALAR) is not None
    assert problem.with_noise(AdditiveBenchmarkNoise()).jac(SCALAR) is None

    scaled = problem.with_scaling(LinspaceBenchmarkScaler())
    assert scaled.with_noise(AdditiveBenchmarkNoise()).jac(SCALAR) is None


class ExpScaler(BenchmarkScaler):
    """Nonlinear scaler without derivative."""

    def scale(self, params):
        return np.exp(params)

    def unscale(self, params):
        return np.log(params)


class ExpScalerWithDerivative(ExpScaler):
    def unscale_derivative(self, params):
        return 1 / params


def test_jac_of_scaled_problem_is_none_if_scaler_has_no_derivative():
    problem = BenchmarkProblem(function=Sphere(), start_params=np.ones(2))
    assert problem.with_scaling(ExpScaler()).jac(SCALAR) is None
    assert problem.with_scaling(ExpScalerWithDerivative()).jac(SCALAR) is not None


@pytest.mark.parametrize(
    "scaler", [LinspaceBenchmarkScaler(), ExpScalerWithDerivative()]
)
@pytest.mark.parametrize(
    "function, solver_type",
    [
        (Sphere(), SCALAR),
        (ShiftedResiduals(), SCALAR),
        (ShiftedResiduals(), LEAST_SQUARES),
        (Contributions(), LIKELIHOOD),
    ],
)
def test_jac_of_scaled_problem_matches_numerical_derivative(
    function, solver_type, scaler
):
    problem = BenchmarkProblem(
        function=function, start_params=np.array([0.7, -1.3])
    ).with_scaling(scaler)

    derivative = problem.jac(solver_type)
    assert derivative is not None
    assert infer_aggregation_level(derivative) == solver_type

    def scaled_fun(x):
        raw = problem.fun(x)
        if solver_type == function.problem_type:
            return raw
        return aggregate_function_value(raw, function.problem_type)

    expected = om.first_derivative(scaled_fun, problem.start_params).derivative
    aaae(derivative(problem.start_params), expected, decimal=5)


def test_jac_of_scaled_problem_with_known_values():
    """At x = (3, 3) the residuals x - 1 are (2, 2) and their jacobian is the identity.

    In the scaled space, a step in the first parameter is ten times as large.

    """

    @om.mark.least_squares
    class Residuals(BenchmarkFunction):
        def fun(self, x):
            return x - 1

        def jac(self, solver_type):
            if solver_type == LEAST_SQUARES:
                return lambda x: np.eye(len(x))
            return lambda x: 2 * (x - 1)

    problem = BenchmarkProblem(
        function=Residuals(), start_params=np.array([3.0, 3.0])
    ).with_scaling(LinspaceBenchmarkScaler(min_scale=0.1, max_scale=10))
    aaae(problem.start_params, np.array([0.3, 30.0]))

    jacobian = problem.jac(LEAST_SQUARES)
    gradient = problem.jac(SCALAR)
    assert jacobian is not None
    assert gradient is not None
    aaae(jacobian(problem.start_params), np.diag([10.0, 0.1]))
    aaae(gradient(problem.start_params), np.array([40.0, 0.4]))


def test_marking_the_jac_of_a_problem_does_not_modify_the_function():
    def gradient(x):
        return 2 * x

    class SphereWithGradient(BenchmarkFunction):
        def fun(self, x):
            return float(x @ x)

        def jac(self, solver_type):
            return gradient if solver_type == SCALAR else None

    problem = BenchmarkProblem(function=SphereWithGradient(), start_params=np.ones(2))
    derivative = problem.jac(SCALAR)
    assert derivative is not None
    assert derivative is not gradient
    assert not hasattr(gradient, "_problem_type")
    aaae(derivative(np.ones(2)), 2 * np.ones(2))


@pytest.mark.parametrize(
    "algorithm, solver_type",
    [("scipy_lbfgsb", SCALAR), ("scipy_ls_lm", LEAST_SQUARES)],
)
def test_problem_can_be_passed_to_minimize(algorithm, solver_type):
    problem = BenchmarkProblem(
        function=ShiftedResiduals(shift=2.0), start_params=np.array([3.0, 0.0])
    )
    res = om.minimize(
        fun=problem.fun,
        params=problem.start_params,
        algorithm=algorithm,
        jac=problem.jac(solver_type),
        bounds=problem.bounds,
    )
    assert res.fun < problem.start_fun
    expected_fun = aggregate_function_value(
        problem.function.fun(res.params), LEAST_SQUARES
    )
    assert np.allclose(res.fun, expected_fun)
    gradient = problem.jac(SCALAR)
    assert gradient is not None
    aaae(gradient(res.params), np.zeros(2), decimal=4)
