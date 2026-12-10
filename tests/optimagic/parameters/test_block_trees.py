import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from optimagic import second_derivative
from optimagic.parameters.block_trees import (
    block_tree_to_hessian,
    block_tree_to_matrix,
    hessian_to_block_tree,
    matrix_to_block_tree,
)
from optimagic.pytree import tree_equal, tree_leaves
from optimagic.typing import PyTreeNamespace


def test_matrix_to_block_tree_array_and_scalar():
    t = {"a": 1.0, "b": np.arange(2)}
    calculated = matrix_to_block_tree(np.arange(9).reshape(3, 3), t, t)

    expected = {
        "a": {"a": np.array(0), "b": np.array([1, 2])},
        "b": {"a": np.array([3, 6]), "b": np.array([[4, 5], [7, 8]])},
    }

    assert _tree_equal_up_to_dtype(calculated, expected)


def test_matrix_to_block_tree_only_params_dfs():
    tree = {
        "a": pd.DataFrame(index=["a", "b"]).assign(value=[1, 2]),
        "b": pd.DataFrame(index=["j", "k", "l"]).assign(value=[3, 4, 5]),
    }

    calculated = matrix_to_block_tree(np.arange(25).reshape(5, 5), tree, tree)

    expected = {
        "a": {
            "a": pd.DataFrame([[0, 1], [5, 6]], columns=["a", "b"], index=["a", "b"]),
            "b": pd.DataFrame(
                [[2, 3, 4], [7, 8, 9]], columns=["j", "k", "l"], index=["a", "b"]
            ),
        },
        "b": {
            "a": pd.DataFrame(
                [[10, 11], [15, 16], [20, 21]],
                index=["j", "k", "l"],
                columns=["a", "b"],
            ),
            "b": pd.DataFrame(
                [[12, 13, 14], [17, 18, 19], [22, 23, 24]],
                index=["j", "k", "l"],
                columns=["j", "k", "l"],
            ),
        },
    }

    assert _tree_equal_up_to_dtype(calculated, expected)


def test_matrix_to_block_tree_single_element():
    tree1 = {"a": 0}
    tree2 = {"b": 1, "c": 2}

    block_tree = {"a": {"b": 0, "c": 1}}
    matrix = np.array([[0, 1]])

    calculated = matrix_to_block_tree(matrix, tree1, tree2)
    assert tree_equal(block_tree, calculated)


# one params df (make sure we don't get a list back)
# dataframe and scalar
# tests against jax


def test_block_tree_to_matrix_array_and_scalar():
    t1 = {"c": np.arange(3), "d": (2.0, 1)}
    t2 = {"a": 1.0, "b": np.arange(2)}

    expected = np.arange(15).reshape(5, 3)

    block_tree = {
        "c": {"a": np.array([0, 3, 6]), "b": np.array([[1, 2], [4, 5], [7, 8]])},
        "d": (
            {"a": np.array(9), "b": np.array([10, 11])},
            {"a": np.array(12), "b": np.array([13, 14])},
        ),
    }

    calculated = block_tree_to_matrix(block_tree, t1, t2)
    assert_array_equal(expected, calculated)


def test_block_tree_to_matrix_only_params_dfs():
    expected = np.arange(25).reshape(5, 5)

    tree = {
        "a": pd.DataFrame(index=["a", "b"]).assign(value=[1, 2]),
        "b": pd.DataFrame(index=["j", "k", "l"]).assign(value=[3, 4, 5]),
    }
    block_tree = {
        "a": {
            "a": pd.DataFrame([[0, 1], [5, 6]], columns=["a", "b"], index=["a", "b"]),
            "b": pd.DataFrame(
                [[2, 3, 4], [7, 8, 9]], columns=["j", "k", "l"], index=["a", "b"]
            ),
        },
        "b": {
            "a": pd.DataFrame(
                [[10, 11], [15, 16], [20, 21]],
                index=["j", "k", "l"],
                columns=["a", "b"],
            ),
            "b": pd.DataFrame(
                [[12, 13, 14], [17, 18, 19], [22, 23, 24]],
                index=["j", "k", "l"],
                columns=["j", "k", "l"],
            ),
        },
    }

    calculated = block_tree_to_matrix(block_tree, tree, tree)
    assert_array_equal(expected, calculated)


def test_block_tree_to_hessian_bijection():
    params = {"a": np.arange(4), "b": [{"c": (1, 2), "d": np.array([5, 6])}]}
    f_tree = {"e": np.arange(3), "f": (5, 6, [7, 8, {"g": 1.0}])}

    n_p = len(tree_leaves(params, namespace=PyTreeNamespace.VALUE))
    n_f = len(tree_leaves(f_tree, namespace=PyTreeNamespace.VALUE))

    expected = np.arange(n_f * n_p**2).reshape(n_f, n_p, n_p)
    block_hessian = hessian_to_block_tree(expected, f_tree, params)
    got = block_tree_to_hessian(block_hessian, f_tree, params)
    assert_array_equal(expected, got)


def test_hessian_to_block_tree_bijection():
    params = {"a": np.arange(4), "b": [{"c": (1, 2), "d": np.array([5, 6])}]}

    def func(params):
        return {"e": params["a"] ** 3, "f": (params["b"][0]["c"][1] / 0.5)}

    expected = second_derivative(func, params).derivative
    hessian = block_tree_to_hessian(expected, func(params), params)
    got = hessian_to_block_tree(hessian, func(params), params)
    assert _tree_equal_up_to_dtype(expected, got)


def test_block_tree_to_matrix_valueerror():
    # test that value error is raised when dimensions don't match
    inner = {"a": 1, "b": 1}
    outer = 1
    block_tree = {"a": 1}  # should have same structure as inner
    with pytest.raises(ValueError):
        block_tree_to_matrix(block_tree, inner, outer)


def test_nested_series_block_tree_roundtrips():
    nested = pd.Series([-np.ones(3), 1.0])
    outer = np.ones(3)
    mat = np.arange(12, dtype=float).reshape(3, 4)

    blocks = matrix_to_block_tree(mat, outer, nested)
    assert isinstance(blocks, pd.Series)
    assert blocks.iloc[0].shape == (3, 3)
    assert blocks.iloc[1].shape == (3,)
    assert_array_equal(block_tree_to_matrix(blocks, outer, nested), mat)

    hess = np.arange(48, dtype=float).reshape(3, 4, 4)
    hess_blocks = hessian_to_block_tree(hess, outer, nested)
    assert_array_equal(block_tree_to_hessian(hess_blocks, outer, nested), hess)


def test_minimize_nonlinear_constraint_with_nested_series():
    from optimagic import NonlinearConstraint, minimize

    def constraint_function(x, y):
        return np.array(x.iloc[0] ** 2 - y.iloc[0])

    def criterion(x):
        return float(np.sum((x.iloc[0] - 1) ** 2))

    y_values = pd.Series([pd.Series([1.0, 2.0, 3.0]), 3.0])
    res = minimize(
        fun=criterion,
        params=pd.Series([-np.ones(3), 1.0]),
        algorithm="scipy_slsqp",
        constraints=NonlinearConstraint(
            func=lambda x: constraint_function(x, y_values),
            value=0.0,
        ),
    )
    assert res.success
    np.testing.assert_allclose(res.params.iloc[0], -np.sqrt([1.0, 2.0, 3.0]), rtol=1e-4)


def _tree_equal_up_to_dtype(left, right):
    # does not compare dtypes for pandas.DataFrame
    return tree_equal(left, right, equality_checkers={pd.DataFrame: _frame_equal})


def _frame_equal(left, right):
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False)
        return True
    except AssertionError:
        return False
