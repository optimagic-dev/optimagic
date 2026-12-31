import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae

import optimagic as om
from optimagic.exceptions import IncompleteBoundsError


def test_differential_evolution_respects_equality_constraint():
    # The constraint is not binding if it is treated as x[0] + x[1] >= -1.
    res = om.minimize(
        fun=lambda x: x @ x,
        params=np.array([1.0, 2.0]),
        algorithm=om.algos.scipy_differential_evolution(seed=0),
        bounds=om.Bounds(lower=np.full(2, -5.0), upper=np.full(2, 5.0)),
        constraints=om.NonlinearConstraint(func=lambda x: x[0] + x[1], value=-1.0),
    )
    aaae(res.params, np.array([-0.5, -0.5]), decimal=4)


def test_shgo_without_bounds_raises():
    with pytest.raises(IncompleteBoundsError):
        om.minimize(
            fun=lambda x: x @ x,
            params=np.array([1.0, 2.0]),
            algorithm="scipy_shgo",
        )


def test_scipy_brute_collects_history():
    res = om.minimize(
        fun=lambda x: float(x @ x),
        params=np.array([1.0, -1.0]),
        algorithm=om.algos.scipy_brute(n_grid_points=4),
        bounds=om.Bounds(lower=np.full(2, -2.0), upper=np.full(2, 2.0)),
    )
    assert res.history is not None
    assert len(res.history.fun) == 16
    assert len(res.history.params) == 16
    assert np.isclose(min(res.history.fun), res.fun)


def test_scipy_differential_evolution_collects_history():
    res = om.minimize(
        fun=lambda x: float(x @ x),
        params=np.array([1.0, -1.0]),
        algorithm=om.algos.scipy_differential_evolution(
            stopping_maxiter=3, population_size_multiplier=2, seed=0, polish=False
        ),
        bounds=om.Bounds(lower=np.full(2, -2.0), upper=np.full(2, 2.0)),
    )
    assert res.history is not None
    assert len(res.history.fun) > 0
    assert len(res.history.params) == len(res.history.fun)
    assert np.isclose(min(res.history.fun), res.fun)
