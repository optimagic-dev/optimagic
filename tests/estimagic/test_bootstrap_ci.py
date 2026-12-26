import itertools

import numpy as np
import pandas as pd
import pytest

from estimagic.bootstrap_ci import calculate_ci, check_inputs
from estimagic.bootstrap_samples import get_bootstrap_indices
from optimagic.pytree import tree_leaves
from optimagic.typing import PyTreeNamespace
from optimagic.utilities import get_rng


def aaae(obj1, obj2, decimal=6):
    arr1 = np.asarray(obj1)
    arr2 = np.asarray(obj2)
    np.testing.assert_array_almost_equal(arr1, arr2, decimal=decimal)


@pytest.fixture()
def setup():
    out = {}

    out["df"] = pd.DataFrame(
        np.array([[1, 10], [2, 7], [3, 6], [4, 5]]), columns=["x1", "x2"]
    )
    out["estimates"] = np.array(
        [[2.0, 8.0], [2.0, 8.0], [2.5, 7.0], [3.0, 6.0], [3.25, 5.75]]
    )

    return out


@pytest.fixture()
def expected():
    out = {}

    out["percentile_ci"] = np.array([[2, 3.225], [5.775, 8.0]])
    out["normal_ci"] = np.array(
        [
            [1.5006105396891194, 3.499389460310881],
            [5.130313521781885, 8.869686478218114],
        ]
    )
    out["basic_ci"] = np.array([[1.775, 3.0], [6.0, 8.225]])
    out["bc_ci"] = np.array([[2, 3.2431809763393855], [5.823074432445328, 8]])
    out["t_ci"] = np.array([[1.775, 3], [6.0, 8.225]])

    return out


def _outcome_fun_series(data):
    return data.mean(axis=0)


def _outcome_func_dict(data):
    return data.mean(axis=0).to_dict()


def _outcome_func_arr(data):
    return np.array(data.mean(axis=0))


TEST_CASES = itertools.product(
    [_outcome_fun_series, _outcome_func_dict, _outcome_func_arr],
    ["percentile", "normal", "basic", "bc", "t"],
)


@pytest.mark.parametrize("outcome, method", TEST_CASES)
def test_ci(outcome, method, setup, expected):

    def outcome_flat(data):
        return tree_leaves(outcome(data), namespace=PyTreeNamespace.VALUE)

    base_outcome = outcome_flat(setup["df"])
    lower, upper = calculate_ci(base_outcome, setup["estimates"], ci_method=method)

    aaae(lower, expected[method + "_ci"][:, 0])
    aaae(upper, expected[method + "_ci"][:, 1])


@pytest.mark.parametrize("ci_level", [0.5, 0.9, 0.95, 0.99])
def test_bc_ci_equals_percentile_ci_without_bias(ci_level):
    # Half of the estimates are below the base outcome, so there is no bias to correct.
    estimates = np.linspace(-1, 1, 1_000).reshape(-1, 1)

    got = calculate_ci([0.0], estimates, ci_method="bc", ci_level=ci_level)
    expected = calculate_ci([0.0], estimates, ci_method="percentile", ci_level=ci_level)

    aaae(got, expected)


def test_check_inputs_data():
    data = "this is not a data frame"
    expected_msg = "Data must be a pandas.DataFrame or pandas.Series."

    with pytest.raises(TypeError) as error:
        check_inputs(data=data)
    assert str(error.value) == expected_msg


def test_check_inputs_weight_by(setup):
    expected_error_msg = "Input 'weight_by' must be None or a column name of 'data'."
    with pytest.raises(ValueError, match=expected_error_msg):
        check_inputs(data=setup["df"], weight_by="this is not a column name of df")


def test_get_bootstrap_indices_heterogeneous_weights():
    data = pd.DataFrame(
        {"id": [0, 1], "w_homogenous": [0.5, 0.5], "w_heterogenous": [0.1, 0.9]}
    )

    res_homogenous = get_bootstrap_indices(
        data, weight_by="w_homogenous", n_draws=1_000, rng=get_rng(seed=0)
    )
    res_heterogenous = get_bootstrap_indices(
        data, weight_by="w_heterogenous", n_draws=1_000, rng=get_rng(seed=0)
    )

    # Given the weights, the first sample mean should be close to 0.5,
    # while the second one should be close to 0.9
    assert np.mean(res_homogenous) < 0.75 < np.mean(res_heterogenous)


def test_check_inputs_cluster_by(setup):
    cluster_by = "this is not a column name of df"
    expected_msg = "Input 'cluster_by' must be None or a column name of 'data'."

    with pytest.raises(ValueError) as error:
        check_inputs(data=setup["df"], cluster_by=cluster_by)
    assert str(error.value) == expected_msg


def test_check_inputs_ci_method(setup):
    ci_method = 4
    expected_msg = (
        "ci_method must be 'percentile', 'bc',"
        f" 't', 'basic' or 'normal', '{ci_method}'"
        f" was supplied"
    )

    with pytest.raises(ValueError) as error:
        check_inputs(data=setup["df"], ci_method=ci_method)
    assert str(error.value) == expected_msg


def test_check_inputs_ci_level(setup):
    ci_level = 666
    expected_msg = "Input 'ci_level' must be in [0,1]."

    with pytest.raises(ValueError) as error:
        check_inputs(data=setup["df"], ci_level=ci_level)
    assert str(error.value) == expected_msg
