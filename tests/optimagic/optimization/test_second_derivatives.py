"""Test that hess and hessp work in minimize and maximize.

The chain rule for the individual parameter transformations is tested in
tests/optimagic/parameters.

"""

import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_almost_equal as aaae

import optimagic as om
from optimagic import mark
from optimagic.exceptions import (
    AliasError,
    InvalidFunctionError,
    InvalidKwargsError,
    MissingInputError,
    UserFunctionRuntimeError,
)
from optimagic.optimization.algorithm import Algorithm, InternalOptimizeResult
from optimagic.typing import AggregationLevel, EvalTask

HESS_ALGORITHMS = [
    "scipy_trust_exact",
    "scipy_dogleg",
    "scipy_trust_ncg",
    "scipy_trust_krylov",
]
HESSP_ALGORITHMS = ["scipy_trust_ncg", "scipy_trust_krylov"]

TARGET = np.array([0.3, 0.4, 0.6, 0.5, 0.2, 0.4])
_RAW = np.arange(36).reshape(6, 6) / 36
MATRIX = _RAW @ _RAW.T + 2 * np.eye(6)


def fun(x):
    deviation = x - TARGET
    return 0.5 * deviation @ MATRIX @ deviation + 0.1 * (deviation**4).sum()


def jac(x):
    deviation = x - TARGET
    return MATRIX @ deviation + 0.4 * deviation**3


def hess(x):
    return MATRIX + np.diag(1.2 * (x - TARGET) ** 2)


def hessp(x, p):
    return hess(x) @ p


SECOND_DERIVATIVES = {"hess": hess, "hessp": hessp}


def _negative(func):
    return lambda *args: -func(*args)


# ======================================================================================
# The optimizer gets the correct derivatives
# ======================================================================================


@mark.minimizer(
    name="derivative_checker",
    solver_type=AggregationLevel.SCALAR,
    is_available=True,
    is_global=False,
    needs_jac=True,
    needs_hess=True,
    needs_bounds=False,
    supports_parallelism=False,
    supports_bounds=False,
    supports_infinite_bounds=False,
    supports_linear_constraints=False,
    supports_nonlinear_constraints=False,
    disable_history=False,
    supports_hessp=True,
)
@dataclass(frozen=True)
class DerivativeChecker(Algorithm):
    """Compare second derivatives with numerical derivatives of the gradient."""

    def _solve_internal_problem(self, problem, x0):
        x = x0 + 0.05 * np.cos(np.arange(len(x0)))
        p = np.sin(1 + np.arange(len(x0)))
        info = {
            # The large step size is needed if problem.jac is a numerical derivative.
            "expected": np.atleast_2d(
                om.first_derivative(problem.jac, x, step_size=1e-3).derivative
            ),
            "direction": p,
        }
        if problem.has_hess:
            info["hess"] = problem.hess(x)
        if problem.has_hessp:
            info["hessp"] = problem.hessp(x, p)
        return InternalOptimizeResult(x=x0, fun=problem.fun(x0), info=info)


CONSTRAINTS = {
    "none": None,
    "fixed": om.FixedConstraint(lambda x: x[[0, 3]]),
    "equality": om.EqualityConstraint(lambda x: x[[0, 3]]),
    "increasing": om.IncreasingConstraint(lambda x: x[:3]),
    "linear": om.LinearConstraint(lambda x: x[:2], weights=1, value=1),
    "probability": om.ProbabilityConstraint(lambda x: x[:3]),
    "covariance": om.FlatCovConstraint(lambda x: x[:3]),
    "sdcorr": om.FlatSDCorrConstraint(lambda x: x),
    "probability_and_covariance": [
        om.ProbabilityConstraint(lambda x: x[:3]),
        om.FlatCovConstraint(lambda x: x[3:]),
    ],
}

START = {
    "none": np.arange(6) / 5,
    "fixed": np.arange(6) / 5,
    "equality": np.ones(6),
    "increasing": np.arange(6) / 5,
    "linear": np.array([0.4, 0.6, 1, 1, 1, 1]),
    "probability": np.array([0.2, 0.3, 0.5, 1, 1, 1]),
    "covariance": np.array([1, 0.2, 1.5, 1, 1, 1]),
    "sdcorr": np.array([1, 1.2, 0.8, 0.1, 0.2, 0.3]),
    "probability_and_covariance": np.array([0.2, 0.3, 0.5, 1, 0.2, 1.5]),
}


@pytest.mark.parametrize("scaling", [False, True], ids=["unscaled", "scaled"])
@pytest.mark.parametrize("closed_form_jac", [True, False], ids=["jac", "numerical_jac"])
@pytest.mark.parametrize("direction", ["minimize", "maximize"])
@pytest.mark.parametrize("name", CONSTRAINTS)
def test_internal_second_derivatives(name, direction, closed_form_jac, scaling):
    func = om.minimize if direction == "minimize" else om.maximize
    convert = (lambda f: f) if direction == "minimize" else _negative

    res = func(
        fun=convert(fun),
        params=START[name],
        algorithm=DerivativeChecker,
        jac=convert(jac) if closed_form_jac else None,
        hess=convert(hess),
        hessp=convert(hessp),
        constraints=CONSTRAINTS[name],
        scaling=scaling,
    )

    info = res.algorithm_output
    assert info is not None
    # Numerical derivatives of numerical derivatives are less precise.
    decimal = 4 if closed_form_jac else 3
    aaae(info["hess"], info["expected"], decimal=decimal)
    aaae(info["hessp"], info["expected"] @ info["direction"], decimal=decimal)


# ======================================================================================
# Solve problems
# ======================================================================================


@pytest.mark.parametrize("algorithm", HESS_ALGORITHMS)
def test_minimize_with_hess(algorithm):
    res = om.minimize(fun, np.zeros(6), algorithm, jac=jac, hess=hess)
    assert res.success
    aaae(res.params, TARGET, decimal=5)


@pytest.mark.parametrize("algorithm", HESS_ALGORITHMS)
def test_maximize_with_hess(algorithm):
    res = om.maximize(
        _negative(fun),
        np.zeros(6),
        algorithm,
        jac=_negative(jac),
        hess=_negative(hess),
    )
    assert res.success
    aaae(res.params, TARGET, decimal=5)


@pytest.mark.parametrize("algorithm", HESSP_ALGORITHMS)
def test_minimize_with_hessp(algorithm):
    res = om.minimize(fun, np.zeros(6), algorithm, jac=jac, hessp=hessp)
    assert res.success
    aaae(res.params, TARGET, decimal=5)


@pytest.mark.parametrize("algorithm", HESSP_ALGORITHMS)
def test_maximize_with_hessp(algorithm):
    res = om.maximize(
        _negative(fun),
        np.zeros(6),
        algorithm,
        jac=_negative(jac),
        hessp=_negative(hessp),
    )
    assert res.success
    aaae(res.params, TARGET, decimal=5)


@pytest.mark.parametrize("closed_form_jac", [True, False], ids=["jac", "numerical_jac"])
@pytest.mark.parametrize("second_derivative", ["hess", "hessp"])
@pytest.mark.parametrize("name", CONSTRAINTS)
def test_minimize_with_constraints(name, second_derivative, closed_form_jac):
    # The solutions are not at the bounds that are implied by the constraints, because
    # the algorithm does not support bounds.
    kwargs: dict[str, Any] = {second_derivative: SECOND_DERIVATIVES[second_derivative]}
    options = {"convergence_gtol_abs": 1e-6 if closed_form_jac else 1e-5}
    res = om.minimize(
        fun,
        START[name],
        "scipy_trust_krylov",
        jac=jac if closed_form_jac else None,
        constraints=CONSTRAINTS[name],
        algo_options=options,
        **kwargs,
    )
    expected = om.minimize(
        fun, START[name], "scipy_lbfgsb", jac=jac, constraints=CONSTRAINTS[name]
    )
    assert res.success
    aaae(res.params, expected.params, decimal=3)
    assert res.fun <= expected.fun + 1e-7


def test_minimize_with_fun_and_jac():
    res = om.minimize(
        fun=lambda x: (fun(x), jac(x)),
        params=START["probability"],
        algorithm="scipy_trust_exact",
        jac=True,
        hess=hess,
        constraints=CONSTRAINTS["probability"],
    )
    assert res.success
    assert np.isclose(res.params[:3].sum(), 1)


def test_second_derivatives_do_not_cause_additional_gradient_evaluations():
    """The conversion with nonlinear transformations re-uses the last gradient."""
    n_jac_calls = 0

    def counting_jac(x):
        nonlocal n_jac_calls
        n_jac_calls += 1
        return jac(x)

    res = om.minimize(
        fun,
        START["probability_and_covariance"],
        "scipy_trust_krylov",
        jac=counting_jac,
        hessp=hessp,
        constraints=CONSTRAINTS["probability_and_covariance"],
    )
    # There is one additional evaluation before the optimizer starts.
    assert res.n_jac_evals is not None
    assert n_jac_calls == res.n_jac_evals + 1
    assert res.history is not None
    assert res.history.task.count(EvalTask.JAC) == res.n_jac_evals


# ======================================================================================
# Params and Hessian as pytrees
# ======================================================================================


@pytest.mark.parametrize("algorithm", HESS_ALGORITHMS)
def test_hess_with_dict_params(algorithm):
    def dict_fun(params):
        return (params["a"] - 1) ** 2 + ((params["b"] - np.arange(2)) ** 2).sum()

    def dict_jac(params):
        return {"a": 2 * (params["a"] - 1), "b": 2 * (params["b"] - np.arange(2))}

    def dict_hess(params):  # noqa: ARG001
        return {
            "a": {"a": 2.0, "b": np.zeros(2)},
            "b": {"a": np.zeros(2), "b": 2 * np.eye(2)},
        }

    res = om.minimize(
        dict_fun,
        params={"a": 4.0, "b": np.array([4.0, 5.0])},
        algorithm=algorithm,
        jac=dict_jac,
        hess=dict_hess,
    )
    assert np.isclose(res.params["a"], 1)
    aaae(res.params["b"], np.arange(2))


@pytest.mark.parametrize("kind", ["hess", "hessp"])
def test_second_derivatives_with_dataframe_params(kind):
    params = pd.DataFrame({"value": np.zeros(6)}, index=list("abcdef"))

    def df_hess(params):
        return pd.DataFrame(
            hess(params["value"].to_numpy()), index=params.index, columns=params.index
        )

    def df_hessp(params, p):
        return p.assign(value=df_hess(params) @ p["value"])

    kwargs: dict[str, Any] = (
        {"hess": df_hess} if kind == "hess" else {"hessp": df_hessp}
    )
    res = om.minimize(
        lambda p: fun(p["value"].to_numpy()),
        params=params,
        algorithm="scipy_trust_ncg",
        jac=lambda p: p.assign(value=jac(p["value"].to_numpy())),
        constraints=om.FixedConstraint(lambda p: p.loc[["b"]]),
        **kwargs,
    )
    assert res.params.loc["b", "value"] == 0
    aaae(jac(res.params["value"].to_numpy())[[0, 2, 3, 4, 5]], np.zeros(5), decimal=4)


# ======================================================================================
# Keyword arguments
# ======================================================================================


def _fun_with_kwargs(x, target):
    return (x - target) @ (x - target)


def _jac_with_kwargs(x, target):
    return 2 * (x - target)


def _hess_with_kwargs(x, target):  # noqa: ARG001
    return 2 * np.eye(len(target))


def _hessp_with_kwargs(x, p, target):  # noqa: ARG001
    assert len(target) == 3
    return 2 * p


@pytest.mark.parametrize("name", ["hess", "hessp"])
def test_second_derivatives_with_kwargs(name):
    kwargs = {"target": np.arange(3)}
    func = _hess_with_kwargs if name == "hess" else _hessp_with_kwargs
    second_derivative: dict[str, Any] = {name: func, f"{name}_kwargs": kwargs}
    res = om.minimize(
        _fun_with_kwargs,
        np.ones(3),
        "scipy_trust_ncg",
        fun_kwargs=kwargs,
        jac=_jac_with_kwargs,
        jac_kwargs=kwargs,
        **second_derivative,
    )
    aaae(res.params, np.arange(3))


@pytest.mark.parametrize("name", ["hess", "hessp"])
def test_second_derivatives_with_args(name):
    func = _hess_with_kwargs if name == "hess" else _hessp_with_kwargs
    second_derivative: dict[str, Any] = {name: func}
    res = om.minimize(
        _fun_with_kwargs,
        np.ones(3),
        "scipy_trust_ncg",
        jac=_jac_with_kwargs,
        args=(np.arange(3),),
        **second_derivative,
    )
    aaae(res.params, np.arange(3))


@pytest.mark.parametrize("name", ["hess_kwargs", "hessp_kwargs"])
def test_args_cannot_be_combined_with_kwargs_of_second_derivatives(name):
    kwargs: dict[str, Any] = {name: {"target": np.arange(3)}}
    with pytest.raises(AliasError, match="args is an alternative to fun_kwargs"):
        om.minimize(
            _fun_with_kwargs,
            np.ones(3),
            "scipy_trust_ncg",
            args=(np.arange(3),),
            **kwargs,
        )


def test_missing_kwargs_of_hessp():
    with pytest.raises(InvalidKwargsError, match="Too few keyword arguments for hessp"):
        om.minimize(fun, np.ones(6), "scipy_trust_ncg", hessp=_hessp_with_kwargs)


def test_hessp_without_direction():
    with pytest.raises(InvalidFunctionError, match="hessp must have at least 2 free"):
        om.minimize(fun, np.ones(6), "scipy_trust_ncg", hessp=hess)


# ======================================================================================
# Missing, unused and invalid second derivatives
# ======================================================================================


@pytest.mark.parametrize("algorithm", HESS_ALGORITHMS)
def test_error_without_second_derivatives(algorithm):
    needed = "hess or hessp" if algorithm in HESSP_ALGORITHMS else "hess"
    with pytest.raises(MissingInputError, match=f"Please provide {needed} or choose"):
        om.minimize(fun, np.zeros(6), algorithm, jac=jac)


@pytest.mark.parametrize("algorithm", ["scipy_trust_exact", "scipy_dogleg"])
def test_error_if_algorithm_needs_hess_but_only_hessp_is_provided(algorithm):
    with pytest.raises(MissingInputError, match="Please provide hess or choose"):
        om.minimize(fun, np.zeros(6), algorithm, jac=jac, hessp=hessp)


@pytest.mark.parametrize("name, func", [("hess", hess), ("hessp", hessp)])
def test_warning_if_algorithm_does_not_use_second_derivatives(name, func):
    with pytest.warns(UserWarning, match=f"You provided {name} but the algorithm"):
        res = om.minimize(fun, np.zeros(6), "scipy_lbfgsb", jac=jac, **{name: func})
    aaae(res.params, TARGET, decimal=4)


def test_no_warning_if_algorithm_uses_one_of_two_second_derivatives():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        om.minimize(
            fun, np.zeros(6), "scipy_trust_exact", jac=jac, hess=hess, hessp=hessp
        )


@pytest.mark.parametrize("decorator", [mark.least_squares, mark.likelihood])
def test_error_if_hess_is_not_scalar(decorator):
    @decorator
    def marked_hess(x):
        return hess(x)

    with pytest.raises(InvalidFunctionError, match="second derivative of the scalar"):
        om.minimize(fun, np.zeros(6), "scipy_trust_exact", hess=marked_hess)


def test_error_if_hess_is_not_callable():
    with pytest.raises(InvalidFunctionError, match="hess must be a callable or None"):
        om.minimize(
            fun,
            np.zeros(6),
            "scipy_trust_exact",
            hess="2-point",  # ty:ignore[invalid-argument-type]
        )


INVALID_AT_START = [
    ({"hess": lambda x: np.eye(3)}, "output of hess and params cannot be aligned"),
    ({"hessp": lambda x, p: np.ones(3)}, "output of hessp and params cannot be"),
    ({"hess": lambda x: np.full((6, 6), np.nan)}, "provided via hess is not finite"),
    ({"hessp": lambda x, p: np.full(6, np.inf)}, "provided via hessp is not finite"),
    ({"hess": lambda x: 1 / 0}, "Error while evaluating hess at start params"),
    ({"hessp": lambda x, p: 1 / 0}, "Error while evaluating hessp at start params"),
]


@pytest.mark.parametrize("kwargs, msg", INVALID_AT_START)
def test_invalid_second_derivatives_at_start(kwargs, msg):
    with pytest.raises(InvalidFunctionError, match=msg):
        om.minimize(fun, np.zeros(6), "scipy_trust_ncg", jac=jac, **kwargs)


# ======================================================================================
# Errors during the optimization
# ======================================================================================


def _hess_that_fails_away_from_start(x):
    if np.any(x != 0):
        raise ValueError("Test error")
    return hess(x)


def _hessp_that_fails_away_from_start(x, p):
    return _hess_that_fails_away_from_start(x) @ p


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hess": _hess_that_fails_away_from_start},
        {"hessp": _hessp_that_fails_away_from_start},
    ],
    ids=["hess", "hessp"],
)
def test_error_handling_during_optimization(kwargs):
    name = next(iter(kwargs))
    with pytest.raises(
        UserFunctionRuntimeError, match=f"error occurred when evaluating {name}"
    ):
        om.minimize(fun, np.zeros(6), "scipy_trust_ncg", jac=jac, **kwargs)

    with pytest.warns(UserWarning, match=f"was caught when evaluating {name}"):
        res = om.minimize(
            fun,
            np.zeros(6),
            "scipy_trust_ncg",
            jac=jac,
            error_handling="continue",
            algo_options={"stopping_maxiter": 5},
            **kwargs,
        )
    assert res.fun < fun(np.zeros(6))


def test_error_if_hess_is_not_finite_during_optimization():
    with pytest.raises(UserFunctionRuntimeError, match="infinite or NaN values"):
        om.minimize(
            fun,
            np.zeros(6),
            "scipy_trust_exact",
            jac=jac,
            hess=lambda x: hess(x) if np.all(x == 0) else np.full((6, 6), np.nan),
        )


# ======================================================================================
# History and logging
# ======================================================================================


def test_second_derivatives_are_part_of_history_and_log(tmp_path):
    options = om.SQLiteLogOptions(tmp_path / "log.db")
    res = om.minimize(
        fun, np.zeros(6), "scipy_trust_exact", jac=jac, hess=hess, logging=options
    )
    assert res.history is not None
    assert res.history.task.count(EvalTask.HESS) == res.n_hess_evals

    log_history = om.SQLiteLogReader.from_options(options).read_history()
    fun_values = [value for value in res.history.fun if value is not None]
    log_values = [value for value in log_history.fun if value is not None]
    aaae(fun_values, log_values)


def test_custom_algorithm_options_are_kept_when_hess_is_used():
    algo = replace(om.algos.scipy_trust_exact(), stopping_maxiter=1)
    res = om.minimize(fun, np.zeros(6), algo, jac=jac, hess=hess)
    assert res.n_iterations == 1
    assert not res.success
