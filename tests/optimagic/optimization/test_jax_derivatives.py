from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

import optimagic as om
from optimagic.config import IS_JAX_INSTALLED
from optimagic.optimization.optimize import minimize

if IS_JAX_INSTALLED:
    import jax
    import jax.numpy as jnp


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
def test_scipy_conference_example():
    def criterion(x):
        first = (x["a"] - jnp.pi) ** 2
        second = jnp.linalg.norm(x["b"] - jnp.arange(3))
        third = jnp.linalg.norm(x["c"] - jnp.eye(2))
        return first + second + third

    start_params = {
        "a": 1.0,
        "b": jnp.ones(3).astype(float),
        "c": jnp.ones((2, 2)).astype(float),
    }

    gradient = jax.grad(criterion)

    res = minimize(
        fun=criterion,
        jac=gradient,
        params=start_params,
        algorithm="scipy_lbfgsb",
    )

    assert isinstance(res.params["b"], jnp.ndarray)
    aaae(res.params["b"], jnp.arange(3))
    aaae(res.params["c"], jnp.eye(2))
    assert np.allclose(res.params["a"], np.pi, atol=1e-4)


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
def test_params_is_jax_scalar():
    def criterion(x):
        return x**2

    res = minimize(
        fun=criterion,
        params=jnp.array(1.0),
        algorithm="scipy_lbfgsb",
        jac=jax.grad(criterion),
    )

    assert isinstance(res.params, jnp.ndarray)
    assert np.allclose(res.params, 0.0)


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
def params_is_1d_array():
    def criterion(x):
        return x @ x

    res = minimize(
        fun=criterion,
        params=jnp.arange(3),
        algorithm="scipy_lbfgsb",
        jac=jax.grad(criterion),
    )

    assert isinstance(res.params, jnp.ndarray)
    assert aaae(res.params, jnp.arange(3))


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
@pytest.mark.parametrize("algorithm", ["scipy_lbfgsb", "scipy_ls_lm"])
def test_dict_output_works(algorithm):
    def criterion(x):
        return {"root_contributions": x, "value": x @ x}

    def scalar_wrapper(x):
        return criterion(x)["value"]

    def ls_wrapper(x):
        return criterion(x)["root_contributions"]

    deriv_dict = {
        "value": jax.grad(scalar_wrapper),
        "root_contributions": jax.jacobian(ls_wrapper),
    }

    res = minimize(
        fun=criterion,
        params=jnp.array([1.0, 2.0, 3.0]),
        algorithm=algorithm,
        jac=deriv_dict,  # ty:ignore[invalid-argument-type]
    )

    assert isinstance(res.params, jnp.ndarray)
    aaae(res.params, np.zeros(3))


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
def test_least_squares_optimizer_pytree():
    def criterion(x):
        return {"root_contributions": x}

    def ls_wrapper(x):
        return criterion(x)["root_contributions"]

    params = {"a": 1.0, "b": 2.0, "c": jnp.array([1.0, 2.0])}
    jac = jax.jacobian(ls_wrapper)

    res = minimize(
        fun=criterion,
        params=params,
        algorithm="scipy_ls_lm",
        jac=jac,
    )

    assert isinstance(res.params, dict)
    assert np.allclose(res.params["a"], 0)
    assert np.allclose(res.params["b"], 0)
    aaae(res.params["c"], np.zeros(2))


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
@pytest.mark.parametrize("second_derivative", ["hess", "hessp"])
@pytest.mark.parametrize("constrained", [False, True])
def test_second_derivatives_with_jax(second_derivative, constrained):
    def criterion(params):
        first = (params["a"] - 2) ** 2 + (params["a"] * params["b"][0] - 1) ** 2
        return first + ((params["b"] - jnp.array([0.2, 0.3, 0.7])) ** 2).sum()

    gradient = jax.grad(criterion)

    def hessian_product(params, p):
        return jax.jvp(gradient, (params,), (p,))[1]

    kwargs: dict[str, Any]
    if second_derivative == "hess":
        kwargs = {"hess": jax.hessian(criterion)}
    else:
        kwargs = {"hessp": hessian_product}

    problem: dict[str, Any] = {
        "fun": criterion,
        "params": {"a": 1.0, "b": jnp.array([0.4, 0.3, 0.3])},
        "jac": gradient,
    }
    if constrained:
        problem["constraints"] = om.ProbabilityConstraint(lambda params: params["b"])

    res = minimize(**problem, algorithm="scipy_trust_krylov", **kwargs)
    expected = minimize(**problem, algorithm="scipy_lbfgsb")

    assert res.success
    aaae(res.params["a"], expected.params["a"], decimal=3)
    aaae(res.params["b"], expected.params["b"], decimal=3)
    if constrained:
        assert np.isclose(res.params["b"].sum(), 1)


@pytest.mark.skipif(not IS_JAX_INSTALLED, reason="Needs jax.")
@pytest.mark.parametrize("start", [1.0, np.ones(1), np.ones(3), np.ones((2, 2))])
def test_jax_hessian_with_different_params(start):
    def criterion(params):
        return ((params - 0.5) ** 2).sum()

    res = minimize(
        fun=criterion,
        params=jnp.array(start),
        algorithm="scipy_trust_exact",
        jac=jax.grad(criterion),
        hess=jax.hessian(criterion),
    )
    aaae(res.params, np.full_like(start, 0.5))
