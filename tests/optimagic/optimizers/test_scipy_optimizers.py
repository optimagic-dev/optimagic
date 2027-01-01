import numpy as np
import pytest
import scipy.optimize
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


TRUST_REGION_ALGORITHMS = {
    "dogleg": om.algos.scipy_dogleg,
    "trust-ncg": om.algos.scipy_trust_ncg,
    "trust-exact": om.algos.scipy_trust_exact,
    "trust-krylov": om.algos.scipy_trust_krylov,
}


@pytest.mark.parametrize("method", TRUST_REGION_ALGORITHMS)
def test_trust_region_algorithms_reproduce_scipy(method):
    def fun(x):
        return ((x - np.arange(4)) ** 4 + (x - 1) ** 2).sum()

    def jac(x):
        return 4 * (x - np.arange(4)) ** 3 + 2 * (x - 1)

    def hess(x):
        return np.diag(12 * (x - np.arange(4)) ** 2 + 2)

    x0 = np.full(4, 5.0)
    algorithm = TRUST_REGION_ALGORITHMS[method](
        convergence_gtol_abs=1e-3,
        stopping_maxiter=6,
        trustregion_initial_radius=0.5,
        trustregion_maximal_radius=0.7,
        trustregion_threshold_acceptance=0.2,
    )
    got = om.minimize(fun, x0, algorithm, jac=jac, hess=hess)
    expected = scipy.optimize.minimize(
        fun,
        x0,
        jac=jac,
        hess=hess,
        method=method,
        options={
            "gtol": 1e-3,
            "maxiter": 6,
            "initial_trust_radius": 0.5,
            "max_trust_radius": 0.7,
            "eta": 0.2,
        },
    )
    aaae(got.params, expected.x)
    assert got.n_iterations == expected.nit == 6
    assert got.success == expected.success
