"""Test many different criterion functions and many sets of constraints.

- only minimize
- only gradient based algorithms scipy_lbfgsb (scalar) and scipy_ls_dogbox (least
  squares)
- closed form and numerical derivatives

"""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_array_almost_equal as aaae

import optimagic as om
from optimagic import mark
from optimagic.examples.criterion_functions import (
    rhe_function_value,
    rhe_gradient,
    rosenbrock_function_value,
    rosenbrock_gradient,
    sos_gradient,
    sos_likelihood_jacobian,
    sos_ls,
    sos_ls_jacobian,
    trid_gradient,
    trid_scalar,
)
from optimagic.exceptions import InvalidConstraintError, InvalidParamsError
from optimagic.optimization.optimize import maximize, minimize
from optimagic.parameters.bounds import Bounds


@mark.likelihood
def logit_loglike(params, y, x):
    """Log-likelihood function of a logit model.

    Args:
        params (pd.DataFrame): The index consists of the parameter names,
            the "value" column are the parameter values.
        y (np.array): 1d numpy array with the dependent variable
        x (np.array): 2d numpy array with the independent variables

    Returns:
        loglike (np.array): 1d numpy array with likelihood contribution  per individual

    """
    if isinstance(params, pd.DataFrame):
        p = params["value"].to_numpy()
    else:
        p = params
    q = 2 * y - 1
    loglikes = np.log(1 / (1 + np.exp(-(q * np.dot(x, p)))))

    return loglikes


FUNC_INFO = {
    "sos": {
        "criterion": sos_ls,
        "gradient": sos_gradient,
        "jacobian": sos_likelihood_jacobian,
        "ls_jacobian": sos_ls_jacobian,
        "default_result": np.zeros(3),
        "fixed_result": [1, 0, 0],
        "entries": ["value", "contributions", "root_contributions"],
        "linear_result": [0.8, 1.6, 0],
        "probability_result": [0.5, 0.5, 0],
    },
    "rotated_hyper_ellipsoid": {
        "criterion": rhe_function_value,
        "gradient": rhe_gradient,
        "entries": ["value", "contributions", "root_contributions"],
        "default_result": np.zeros(3),
        "fixed_result": [1, 0, 0],
        "linear_result": [0.571428571, 1.714285714, 0],
        "probability_result": [0.4, 0.6, 0],
    },
    "rosenbrock": {
        "criterion": rosenbrock_function_value,
        "gradient": rosenbrock_gradient,
        "entries": ["value", "contributions"],
        "default_result": np.ones(3),
        "linear_result": "unknown",
        "probability_result": "unknown",
    },
    "trid": {
        "criterion": trid_scalar,
        "gradient": trid_gradient,
        "entries": ["value"],
        "default_result": [3, 4, 3],
        "fixed_result": [1, 2.666666667, 2.333333333],
        "equality_result": [3, 3, 3],
        "pairwise_equality_result": [3.333333333, 3.333333333, 2.666666667],
        "increasing_result": [2.666666667, 3.3333333, 3.3333333],
        "decreasing_result": "unknown",
        "linear_result": [1.185185185, 1.4074074069999998, 1.703703704],
        "probability_result": [0.272727273, 0.727272727, 1.363636364],
        "covariance_result": "unknown",
        "sdcorr_result": "unknown",
    },
}

CONSTR_INFO = {
    "numpy": {
        "fixed": om.FixedConstraint(selector=lambda x: x[0]),
        "equality": om.EqualityConstraint(selector=lambda x: x[[0, 1, 2]]),
        "pairwise_equality": om.PairwiseEqualityConstraint(
            selectors=[lambda x: x[0], lambda x: x[1]]
        ),
        "increasing": om.IncreasingConstraint(selector=lambda x: x[[1, 2]]),
        "decreasing": om.DecreasingConstraint(selector=lambda x: x[[0, 1]]),
        "linear": om.LinearConstraint(
            selector=lambda x: x[[0, 1]], value=4, weights=[1, 2]
        ),
        "probability": om.ProbabilityConstraint(selector=lambda x: x[[0, 1]]),
        "covariance": om.FlatCovConstraint(selector=lambda x: x[[0, 1, 2]]),
        "sdcorr": om.FlatSDCorrConstraint(selector=lambda x: x[[0, 1, 2]]),
    },
    "pandas": {
        "fixed": om.FixedConstraint(selector=lambda p: p.loc[0]),
        "equality": om.EqualityConstraint(selector=lambda p: p.loc[[0, 1, 2]]),
        "pairwise_equality": om.PairwiseEqualityConstraint(
            selectors=[lambda p: p.loc[0], lambda p: p.loc[1]]
        ),
        "increasing": om.IncreasingConstraint(selector=lambda p: p.loc[[1, 2]]),
        "decreasing": om.DecreasingConstraint(selector=lambda p: p.loc[[0, 1]]),
        "linear": om.LinearConstraint(
            selector=lambda p: p.loc[[0, 1]], value=4, weights=[1, 2]
        ),
        "probability": om.ProbabilityConstraint(selector=lambda p: p.loc[[0, 1]]),
        "covariance": om.FlatCovConstraint(selector=lambda p: p.loc[[0, 1, 2]]),
        "sdcorr": om.FlatSDCorrConstraint(selector=lambda p: p.loc[[0, 1, 2]]),
    },
}


START_INFO = {
    "fixed": [1, 1.5, 4.5],
    "equality": [1, 1, 1],
    "pairwise_equality": [2, 2, 3],
    "increasing": [1, 2, 3],
    "decreasing": [3, 2, 1],
    "linear": [2, 1, 3],
    "probability": [0.8, 0.2, 3],
    "covariance": [2, 1, 2],
    "sdcorr": [2, 2, 0.5],
}

KNOWN_FAILURES = {
    ("rosenbrock", "equality"),
    ("rosenbrock", "decreasing"),  # imprecise
}

PARAMS_TYPES = ["numpy", "pandas"]

test_cases = []
for crit_name in FUNC_INFO:
    for ptype in PARAMS_TYPES:
        for constr_name in CONSTR_INFO[ptype]:
            unknown_res = FUNC_INFO[crit_name].get(f"{constr_name}_result") == "unknown"
            known_failure = (crit_name, constr_name) in KNOWN_FAILURES
            if not any([unknown_res, known_failure]):
                for deriv in None, FUNC_INFO[crit_name]["gradient"]:
                    test_cases.append(
                        (crit_name, "scipy_lbfgsb", deriv, constr_name, ptype)
                    )

                if "root_contributions" in FUNC_INFO[crit_name]["entries"]:  # ty:ignore[unsupported-operator]
                    for deriv in [FUNC_INFO[crit_name].get("ls_jacobian"), None]:
                        test_cases.append(
                            (crit_name, "scipy_ls_dogbox", deriv, constr_name, ptype)
                        )


@pytest.mark.parametrize(
    "criterion_name, algorithm, derivative, constraint_name, params_type",
    test_cases,
)
def test_constrained_minimization(
    criterion_name, algorithm, derivative, constraint_name, params_type
):
    constraints = CONSTR_INFO[params_type][constraint_name]
    criterion = FUNC_INFO[criterion_name]["criterion"]
    if params_type == "pandas":
        params = pd.Series(START_INFO[constraint_name], name="value").to_frame()
    else:
        params = np.array(START_INFO[constraint_name])

    res = minimize(
        fun=criterion,  # ty:ignore[invalid-argument-type]
        params=params,
        algorithm=algorithm,
        jac=derivative,
        constraints=constraints,
        algo_options={"convergence.ftol_rel": 1e-12},
    )

    if params_type == "pandas":
        calculated = res.params["value"].to_numpy()
    else:
        calculated = res.params

    expected = FUNC_INFO[criterion_name].get(
        f"{constraint_name}_result", FUNC_INFO[criterion_name]["default_result"]
    )

    aaae(calculated, expected, decimal=4)  # ty:ignore[invalid-argument-type]


@pytest.mark.filterwarnings("ignore:Specifying constraints as a dictionary is")
def test_fix_that_differs_from_start_value_raises_an_error():
    # We use the old constraint interface here, as the new interface prohibits the
    # usage of the 'value' attribute, rendering the test useless.
    # TODO: Remove this test when the old constraint interface is deprecated.
    with pytest.raises(InvalidParamsError):
        minimize(
            fun=lambda x: x @ x,
            params=np.arange(3),
            algorithm="scipy_lbfgsb",
            constraints=[{"selector": lambda x: x[1], "value": 10, "type": "fixed"}],
        )


def test_three_independent_constraints():
    params = np.arange(10)
    params[0] = 2

    constraints = [
        om.FlatCovConstraint(lambda x: x[[0, 1, 2]]),
        om.FixedConstraint(lambda x: x[[4, 5]]),
        om.LinearConstraint(lambda x: x[[7, 8]], value=15, weights=1),
    ]

    res = minimize(
        fun=lambda x: x @ x,
        params=params,
        algorithm="scipy_lbfgsb",
        constraints=constraints,
        algo_options={"convergence.ftol_rel": 1e-12},
    )
    expected = np.array([0] * 4 + [4, 5] + [0] + [7.5] * 2 + [0])

    # TODO: Increase precision back to decimal=4. The reduced precision is likely due
    # to the re-written L-BFGS-B algorithm in SciPy 1.15.
    # See https://github.com/optimagic-dev/optimagic/issues/556.
    aaae(res.params, expected, decimal=3)


def test_constraints_as_tuple():
    constraints = (
        om.FixedConstraint(lambda x: x[[0]]),
        om.IncreasingConstraint(lambda x: x[[1, 2]]),
    )

    res = minimize(
        fun=lambda x: x @ x,
        params=np.array([1.0, 2.0, 3.0]),
        algorithm="scipy_lbfgsb",
        constraints=constraints,
    )
    aaae(res.params, [1, 0, 0], decimal=4)


INVALID_CONSTRAINT_COMBIS = [
    [
        om.FlatCovConstraint(lambda x: x[[1, 0, 2]]),
        om.ProbabilityConstraint(lambda x: x[[0, 1]]),
    ],
    [
        om.FlatCovConstraint(lambda x: x[[6, 3, 5, 2, 1, 4]]),
        om.IncreasingConstraint(lambda x: x[[0, 1, 2]]),
    ],
]


@pytest.mark.parametrize("constraints", INVALID_CONSTRAINT_COMBIS)
def test_incompatible_constraints_raise_errors(constraints):
    params = np.arange(10)

    with pytest.raises(InvalidConstraintError):
        minimize(
            fun=lambda x: x @ x,
            params=params,
            algorithm="scipy_lbfgsb",
            constraints=constraints,
        )


def test_bug_from_copenhagen_presentation():
    # Make sure maximum of work hours is optimal
    def u(params):
        return params["work"]["hours"] ** 2

    start_params = {
        "work": {"hourly_wage": 25.5, "hours": 2_000},
        "time_budget": 24 * 7 * 365,
    }

    def return_all_but_working_hours(params):
        out = deepcopy(params)
        del out["work"]["hours"]
        return out

    res = maximize(
        fun=u,
        params=start_params,
        algorithm="scipy_lbfgsb",
        constraints=[
            om.FixedConstraint(selector=return_all_but_working_hours),
            om.IncreasingConstraint(lambda p: [p["work"]["hours"], p["time_budget"]]),
        ],
        bounds=Bounds(lower={"work": {"hours": 0}}),
    )

    assert np.allclose(res.params["work"]["hours"], start_params["time_budget"])


def test_constraint_inheritance():
    """Test that probability constraint applies both sets of parameters in a pairwise
    equality constraint, no matter to which set they were applied originally.
    """
    for loc in [[0, 1], [2, 3]]:

        def selector(x, loc=loc):
            # bind loc to the function
            return x[loc]

        constraints = [
            om.PairwiseEqualityConstraint(
                selectors=[lambda x: x[[0, 1]], lambda x: x[[3, 2]]]
            ),
            om.ProbabilityConstraint(selector),
        ]

        res = minimize(
            fun=lambda x: x @ x,
            params=np.array([0.1, 0.9, 0.9, 0.1]),
            algorithm="scipy_lbfgsb",
            constraints=constraints,
        )
        aaae(res.params, [0.5] * 4)


def test_invalid_start_params():
    def criterion(x):
        return np.dot(x, x)

    x = np.arange(3)

    with pytest.raises(InvalidParamsError):
        minimize(
            criterion,
            params=x,
            algorithm="scipy_lbfgsb",
            constraints=om.ProbabilityConstraint(selector=lambda x: x[[1, 2]]),
        )


def test_probability_constraint_with_zero_fix_on_selector_element():
    """x0 and x2 are fixed to zero; x1, x3 and x4 live on the simplex.

    The target is infeasible: it puts weight 0.5 on a fixed entry and mass 1.8
    on the free entries. The solution is the orthogonal projection of the free
    target onto the plane x1 + x3 + x4 = 1, so each free entry gives up the
    same surplus share (1.8 - 1) / 3.

    """
    target = np.array([0.5, 0.8, 0.0, 0.4, 0.6])

    res = minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=np.array([0.0, 0.1, 0.0, 0.1, 0.8]),
        algorithm="scipy_lbfgsb",
        constraints=[
            om.ProbabilityConstraint(lambda x: x[[0, 1, 2, 3, 4]]),
            om.FixedConstraint(lambda x: x[[0, 2]]),
        ],
    )

    aaae(res.params, [0.0, 8 / 15, 0.0, 2 / 15, 5 / 15], decimal=4)


def test_probability_constraint_with_non_zero_fix_on_selector_element():
    """x0 is fixed to 0.2; x1, x2 and x3 share the remaining mass of 0.8.

    The target is infeasible in both ways: it wants 0.5 on the fixed entry and
    mass 1.5 on the free entries. The solution is the orthogonal projection of
    the free target onto the plane x1 + x2 + x3 = 0.8, i.e. each free entry
    gives up the same surplus share (1.5 - 0.8) / 3.

    """
    target = np.array([0.5, 0.7, 0.3, 0.5])

    res = minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=np.array([0.2, 0.05, 0.7, 0.05]),
        algorithm="scipy_lbfgsb",
        constraints=[
            om.ProbabilityConstraint(lambda x: x[[0, 1, 2, 3]]),
            om.FixedConstraint(lambda x: x[[0]]),
        ],
    )

    aaae(res.params, [0.2, 7 / 15, 1 / 15, 4 / 15], decimal=4)


def test_probability_constraint_with_multiple_non_zero_fixes():
    """x0 = 0.1 and x3 = 0.3 are fixed; x1 and x2 share the remaining 0.6.

    The free target (0.9, 0.5) carries surplus mass 0.8; projecting onto the
    line x1 + x2 = 0.6 subtracts 0.4 from each free entry.

    """
    target = np.array([0.4, 0.9, 0.5, 0.0])

    res = minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=np.array([0.1, 0.1, 0.5, 0.3]),
        algorithm="scipy_lbfgsb",
        constraints=[
            om.ProbabilityConstraint(lambda x: x[[0, 1, 2, 3]]),
            om.FixedConstraint(lambda x: x[[0, 3]]),
        ],
    )

    aaae(res.params, [0.1, 0.5, 0.1, 0.3], decimal=4)


def test_probability_constraint_with_fixed_original_pivot():
    """The pivot entry x2 is fixed to 0.2; x0 and x1 share mass 0.8.

    The solution is the orthogonal projection of the free target (0.8, 0.6)
    onto the line x0 + x1 = 0.8: both entries give up half of the surplus 0.6.

    """
    target = np.array([0.8, 0.6, 0.5])

    res = minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=np.array([0.05, 0.75, 0.2]),
        algorithm="scipy_lbfgsb",
        constraints=[
            om.ProbabilityConstraint(lambda x: x),
            om.FixedConstraint(lambda x: x[[2]]),
        ],
    )

    aaae(res.params, [0.5, 0.3, 0.2], decimal=4)


def test_covariance_constraint_in_2_by_2_case():
    spector_data = sm.datasets.spector.load_pandas()
    spector_data.exog = sm.add_constant(spector_data.exog)
    x_df = sm.add_constant(spector_data.exog)

    start_params = np.array([-10, 2, 0.2, 2])
    kwargs = {"y": spector_data.endog, "x": x_df.to_numpy()}

    result = maximize(
        fun=logit_loglike,
        fun_kwargs=kwargs,
        params=start_params,
        algorithm="scipy_lbfgsb",
        constraints=om.FlatCovConstraint(selector=lambda x: x[[1, 2, 3]]),
    )

    expected = np.array([-13.0213351, 2.82611417, 0.09515704, 2.37867869])
    aaae(result.params, expected, decimal=4)


# The first parameter of a covariance constraint is a variance, the first parameter of a
# sdcorr constraint is a standard deviation. Both can be fixed or have bounds.
# name: (constraint, start params, optimum without a fix or bounds, lower and upper
# bound of the first parameter)
FIRST_PARAMETER_CASES = {
    "covariance": (
        om.FlatCovConstraint(),
        np.array([5.0, 0.1, 2.0, 0.2, 0.3, 3.0]),
        np.array([1.0, 0.3, 2.5, 0.2, 0.4, 3.5]),
        (4.0, 9.0),
    ),
    "sdcorr": (
        om.FlatSDCorrConstraint(),
        np.array([2.5, 2.0, 3.0, 0.1, 0.2, 0.3]),
        np.array([1.0, 1.5, 2.5, 0.2, 0.1, 0.3]),
        (2.0, 3.0),
    ),
}


@pytest.mark.parametrize(
    "constraint, start, target, first_bounds",
    list(FIRST_PARAMETER_CASES.values()),
    ids=list(FIRST_PARAMETER_CASES),
)
def test_fixed_first_parameter_of_covariance_and_sdcorr_constraints(
    constraint, start, target, first_bounds
):
    res = minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=start,
        algorithm="scipy_lbfgsb",
        constraints=[constraint, om.FixedConstraint(lambda x: x[0])],
        algo_options={"convergence.ftol_rel": 1e-12},
    )

    aaae(res.params, [start[0], *target[1:]], decimal=4)


@pytest.mark.parametrize("binding", ["lower", "upper"])
@pytest.mark.parametrize(
    "constraint, start, target, first_bounds",
    list(FIRST_PARAMETER_CASES.values()),
    ids=list(FIRST_PARAMETER_CASES),
)
def test_bounds_on_first_parameter_of_covariance_and_sdcorr_constraints(
    constraint, start, target, first_bounds, binding
):
    lower, upper = np.full(6, -np.inf), np.full(6, np.inf)
    lower[0], upper[0] = first_bounds
    # the first parameter wants to go below the lower or above the upper bound
    target = np.array([1.0 if binding == "lower" else 20.0, *target[1:]])
    expected_first = first_bounds[0] if binding == "lower" else first_bounds[1]

    res = minimize(
        fun=lambda x: np.sum((x - target) ** 2),
        params=start,
        algorithm="scipy_lbfgsb",
        constraints=constraint,
        bounds=Bounds(lower=lower, upper=upper),
        algo_options={"convergence.ftol_rel": 1e-12},
    )

    aaae(res.params, [expected_first, *target[1:]], decimal=4)
