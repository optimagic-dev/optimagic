"""Define the medium scale CUTEst Benchmark Set.

This benchmark set contains 60 test cases for nonlinear least squares
solvers. It was used to benchmark all modern model based non-linear
derivative free least squares solvers (e.g. POUNDERS, DFOGN, DFOLS).

The parameter dimensions are of medium scale, varying between 25 and 100.

The benchmark set is based on Table 3 in Cartis and Roberts (2019). The docstring of
each function names the source that is cited in CUTEst and links to the original
definition. Some implementations are based on the AMPL versions of the problems:
https://vanderbei.princeton.edu/ampl/nlmodels/cute/index.html

The start parameters, bounds and all residuals are tested against the original
definitions, see ``.tools/benchmark_references/create_reference_values.py``.

In a few cases, a SIF file contradicts the source it cites or its own description. We
then follow the source. This is the case for the following problems:
- broydn_bd: Squares and cubes are interchanged in some residuals.
- brownale: The product only contains the first ten parameters.
- luksan22: The last parameter is missing in the last residual because of a wrong
  indentation.
- morebvne: The last residual contains the second to last parameter instead of the last.
- penalty_1: The scaling factor is 1e-5 instead of its square root.
- watsonne: The squared sum only contains the first twelve parameters and the value
  of 1 / 29 is wrong.
- yatpsq_1 and yatpsq_2: The multiplier of the row is used for the column.

References:
- Brown and Saad (1990), Hybrid Krylov Methods for Nonlinear Systems of Equations, SIAM
  Journal on Scientific and Statistical Computing 11, pp. 450-481.
- Buckley (1989), Test functions for unconstrained minimization, Technical Report
  1989CS-3, Dalhousie University.
- Cartis and Roberts (2019), A derivative-free Gauss-Newton method, Mathematical
  Programming Computation 11(4), pp. 631-674, https://arxiv.org/abs/1710.11005.
- Conn, Gould, Lescrenier and Toint (1988), Performance of a multifrontal scheme for
  partially separable optimization, Report 88/4, FUNDP Namur.
- Irani, Kamat, Ribbens, Walker and Watson (1991), Experiments with conjugate gradient
  algorithms for homotopy curve tracking, SIAM Journal on Optimization 1, pp. 222-251.
- Kaporin and Axelsson (1995), On a class of nonlinear equation solvers based on the
  residual norm reduction over a sequence of affine subspaces, SIAM Journal on
  Scientific Computing 16(1).
- Luksan (1996), Hybrid methods for large sparse nonlinear least squares, Journal of
  Optimization Theory and Applications 89(3), pp. 575-595,
  https://doi.org/10.1007/BF02275350.
- More (1989), A collection of nonlinear model problems, Argonne National Laboratory
  MCS-P60-0289.
- More, Garbow and Hillstrom (1981), Testing Unconstrained Optimization Software, ACM
  Transactions on Mathematical Software 7(1), pp. 17-41,
  https://doi.org/10.1145/355934.355936.
- OPTIMA user manual (1989), issue 8, Numerical Optimization Centre, Hatfield
  Polytechnic.
- Shadid (1989), Experimental and computational study of the stability of natural
  convection flow in an inclined enclosure, PhD thesis, University of Minnesota.
- Toint (1978), Some numerical results using a sparse matrix updating formula in
  unconstrained optimization, Mathematics of Computation 32(114), pp. 839-852.

"""

import math
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from optimagic import mark
from optimagic.benchmarking.benchmark_problem import (
    BenchmarkFunction,
    BenchmarkProblem,
    BenchmarkSolution,
    DerivativeFunction,
)
from optimagic.benchmarking.more_wild import (
    BrownAlmostLinear,
    LinearFullRank,
    LinearRankOne,
    Watson,
)
from optimagic.config import IS_NUMBA_INSTALLED
from optimagic.parameters.bounds import Bounds
from optimagic.typing import AggregationLevel

if IS_NUMBA_INSTALLED:
    from numba import njit
else:

    def njit(func):
        return func


chnrsbne_alfa = np.array(
    [
        1.25,
        1.40,
        2.40,
        1.40,
        1.75,
        1.20,
        2.25,
        1.20,
        1.00,
        1.10,
        1.50,
        1.60,
        1.25,
        1.25,
        1.20,
        1.20,
        1.40,
        0.50,
        0.50,
        1.25,
        1.80,
        0.75,
        1.25,
        1.40,
        1.60,
        2.00,
        1.00,
        1.60,
        1.25,
        2.75,
        1.25,
        1.25,
        1.25,
        3.00,
        1.50,
        2.00,
        1.25,
        1.40,
        1.80,
        1.50,
        2.20,
        1.40,
        1.50,
        1.25,
        2.00,
        1.50,
        1.25,
        1.40,
        0.60,
        1.50,
    ]
)


@mark.least_squares
@dataclass(frozen=True)
class Luksan11(BenchmarkFunction):
    """The LUKSAN11 function from the CUTEst collection.

    Source: Problem 11 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN11.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN11.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 47.1; the global minimum
    # is zero.
    multimodal = True
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan11(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan11_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan11_gradient
        return None


def _luksan11(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(2 * (dim_in - 1))
    fvec[::2] = 20 * x[:-1] / (1 + x[:-1] ** 2) - 10 * x[1:]
    fvec[1::2] = x[:-1] - 1
    return fvec


def _luksan11_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    i = np.arange(len(x) - 1)
    jac = np.zeros((2 * len(i), len(x)))
    jac[2 * i, i] = 20 * (1 - x[:-1] ** 2) / (1 + x[:-1] ** 2) ** 2
    jac[2 * i, i + 1] = -10
    jac[2 * i + 1, i] = 1
    return jac


def _luksan11_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _luksan11(x)
    gradient = np.zeros(len(x))
    gradient[:-1] = (
        fvec[::2] * 20 * (1 - x[:-1] ** 2) / (1 + x[:-1] ** 2) ** 2 + fvec[1::2]
    )
    gradient[1:] -= 10 * fvec[::2]
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Luksan12(BenchmarkFunction):
    """The LUKSAN12 function from the CUTEst collection.

    Source: Problem 12 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN12.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN12.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 4292.2 and a better one
    # with 2762.8.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan12(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan12_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan12_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 5 and (n_params - 2) % 3 == 0


def _luksan12(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    n = (dim_in - 2) // 3
    i = np.arange(0, 3 * n, 3)
    fvec = np.zeros(6 * n)
    fvec[::6] = 10 * (x[i] ** 2 - x[i + 1])
    fvec[1::6] = x[i + 2] - 1
    fvec[2::6] = (x[i + 3] - 1) ** 2
    fvec[3::6] = (x[i + 4] - 1) ** 3
    fvec[4::6] = x[i] ** 2 * x[i + 3] + np.sin(x[i + 3] - x[i + 4]) - 10
    fvec[5::6] = x[i + 1] + (x[i + 2] ** 4) * (x[i + 3] ** 2) - 20
    return fvec


def _luksan12_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = (len(x) - 2) // 3
    i = np.arange(0, 3 * n, 3)
    k = 2 * i
    cos = np.cos(x[i + 3] - x[i + 4])
    jac = np.zeros((6 * n, len(x)))
    jac[k, i] = 20 * x[i]
    jac[k, i + 1] = -10
    jac[k + 1, i + 2] = 1
    jac[k + 2, i + 3] = 2 * (x[i + 3] - 1)
    jac[k + 3, i + 4] = 3 * (x[i + 4] - 1) ** 2
    jac[k + 4, i] = 2 * x[i] * x[i + 3]
    jac[k + 4, i + 3] = x[i] ** 2 + cos
    jac[k + 4, i + 4] = -cos
    jac[k + 5, i + 1] = 1
    jac[k + 5, i + 2] = 4 * x[i + 2] ** 3 * x[i + 3] ** 2
    jac[k + 5, i + 3] = 2 * x[i + 2] ** 4 * x[i + 3]
    return jac


def _luksan12_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = (len(x) - 2) // 3
    i = np.arange(0, 3 * n, 3)
    f0, f1, f2, f3, f4, f5 = _luksan12(x).reshape(n, 6).T
    cos = np.cos(x[i + 3] - x[i + 4])
    gradient = np.zeros(len(x))
    gradient[i] += 20 * x[i] * f0 + 2 * x[i] * x[i + 3] * f4
    gradient[i + 1] += -10 * f0 + f5
    gradient[i + 2] += f1 + 4 * x[i + 2] ** 3 * x[i + 3] ** 2 * f5
    gradient[i + 3] += (
        2 * (x[i + 3] - 1) * f2
        + (x[i] ** 2 + cos) * f4
        + 2 * x[i + 2] ** 4 * x[i + 3] * f5
    )
    gradient[i + 4] += 3 * (x[i + 4] - 1) ** 2 * f3 - cos * f4
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Luksan13(BenchmarkFunction):
    """The LUKSAN13 function from the CUTEst collection.

    Source: Problem 13 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN13.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN13.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 25395.2 and a better one
    # with 25188.9.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan13(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan13_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan13_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 5 and (n_params - 2) % 3 == 0


def _luksan13(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    n = (dim_in - 2) // 3
    fvec = np.zeros(n * 7)
    i = np.arange(n)
    k = i * 7
    fvec[k] = 10 * (x[3 * i] ** 2 - x[3 * i + 1])
    fvec[k + 1] = 10 * (x[3 * i + 1] ** 2 - x[3 * i + 2])
    fvec[k + 2] = (x[3 * i + 2] - x[3 * i + 3]) ** 2
    fvec[k + 3] = (x[3 * i + 3] - x[3 * i + 4]) ** 2
    fvec[k + 4] = x[3 * i] + x[3 * i + 1] ** 2 + x[3 * i + 2] - 30
    fvec[k + 5] = x[3 * i + 1] - x[3 * i + 2] ** 2 + x[3 * i + 3] - 10
    fvec[k + 6] = x[3 * i] * x[3 * i + 4] - 10

    return fvec


def _luksan13_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = (len(x) - 2) // 3
    i = np.arange(0, 3 * n, 3)
    k = np.arange(0, 7 * n, 7)
    jac = np.zeros((7 * n, len(x)))
    jac[k, i] = 20 * x[i]
    jac[k, i + 1] = -10
    jac[k + 1, i + 1] = 20 * x[i + 1]
    jac[k + 1, i + 2] = -10
    jac[k + 2, i + 2] = 2 * (x[i + 2] - x[i + 3])
    jac[k + 2, i + 3] = -2 * (x[i + 2] - x[i + 3])
    jac[k + 3, i + 3] = 2 * (x[i + 3] - x[i + 4])
    jac[k + 3, i + 4] = -2 * (x[i + 3] - x[i + 4])
    jac[k + 4, i] = 1
    jac[k + 4, i + 1] = 2 * x[i + 1]
    jac[k + 4, i + 2] = 1
    jac[k + 5, i + 1] = 1
    jac[k + 5, i + 2] = -2 * x[i + 2]
    jac[k + 5, i + 3] = 1
    jac[k + 6, i] = x[i + 4]
    jac[k + 6, i + 4] = x[i]
    return jac


def _luksan13_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = (len(x) - 2) // 3
    i = np.arange(0, 3 * n, 3)
    f0, f1, f2, f3, f4, f5, f6 = _luksan13(x).reshape(n, 7).T
    temp_1 = 2 * (x[i + 2] - x[i + 3]) * f2
    temp_2 = 2 * (x[i + 3] - x[i + 4]) * f3
    gradient = np.zeros(len(x))
    gradient[i] += 20 * x[i] * f0 + f4 + x[i + 4] * f6
    gradient[i + 1] += -10 * f0 + 20 * x[i + 1] * f1 + 2 * x[i + 1] * f4 + f5
    gradient[i + 2] += -10 * f1 + temp_1 + f4 - 2 * x[i + 2] * f5
    gradient[i + 3] += -temp_1 + temp_2 + f5
    gradient[i + 4] += -temp_2 + x[i] * f6
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Luksan14(BenchmarkFunction):
    """The LUKSAN14 function from the CUTEst collection.

    Source: Problem 14 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN14.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN14.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 124.4 and a better one
    # with 123.9.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan14(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan14_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan14_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 5 and (n_params - 2) % 3 == 0


def _luksan14(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    dim_out = 7 * (dim_in - 2) // 3
    fvec = np.zeros(dim_out, dtype=np.float64)

    for i in range(0, dim_in - 2, 3):
        k = (i // 3) * 7
        fvec[k : k + 7] = [
            10 * (x[i] ** 2 - x[i + 1]),
            x[i + 1] + x[i + 2] - 2,
            x[i + 3] - 1,
            x[i + 4] - 1,
            x[i] + 3 * x[i + 1],
            x[i + 2] + x[i + 3] - 2 * x[i + 4],
            10 * (x[i + 1] ** 2 - x[i + 4]),
        ]

    return fvec


def _luksan14_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = (len(x) - 2) // 3
    i = np.arange(0, 3 * n, 3)
    k = np.arange(0, 7 * n, 7)
    jac = np.zeros((7 * n, len(x)))
    jac[k, i] = 20 * x[i]
    jac[k, i + 1] = -10
    jac[k + 1, i + 1] = 1
    jac[k + 1, i + 2] = 1
    jac[k + 2, i + 3] = 1
    jac[k + 3, i + 4] = 1
    jac[k + 4, i] = 1
    jac[k + 4, i + 1] = 3
    jac[k + 5, i + 2] = 1
    jac[k + 5, i + 3] = 1
    jac[k + 5, i + 4] = -2
    jac[k + 6, i + 1] = 20 * x[i + 1]
    jac[k + 6, i + 4] = -10
    return jac


def _luksan14_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = (len(x) - 2) // 3
    i = np.arange(0, 3 * n, 3)
    f0, f1, f2, f3, f4, f5, f6 = _luksan14(x).reshape(n, 7).T
    gradient = np.zeros(len(x))
    gradient[i] += 20 * x[i] * f0 + f4
    gradient[i + 1] += -10 * f0 + f1 + 3 * f4 + 20 * x[i + 1] * f6
    gradient[i + 2] += f1 + f5
    gradient[i + 3] += f2 + f5
    gradient[i + 4] += f3 - 2 * f5 - 10 * f6
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Luksan15(BenchmarkFunction):
    """The LUKSAN15 function from the CUTEst collection.

    Source: Problem 15 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN15.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN15.SIF>`_

    """

    # The derivative of the absolute value is not defined at zero.
    differentiable = False
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan15(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan15_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan15_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 4 and n_params % 2 == 0


def _luksan15(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    dim_out = (dim_in - 2) * 2
    temp = np.zeros((dim_out, 3), dtype=np.float64)
    y = np.tile([35.8, 11.2, 6.2, 4.4], dim_out // 4)

    for p in range(1, 4):
        k = 0
        for i in range(0, dim_in - 2, 2):
            for j in range(1, 5):
                temp[k, p - 1] = (p**2 / j) * np.abs(
                    x[i] * (x[i + 1] ** 2) * (x[i + 2] ** 3) * (x[i + 3] ** 4)
                ) ** (1 / (p * j))

                k += 1

    fvec = y - np.sum(temp, axis=1)

    return fvec


def _luksan15_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    outer, inner = _calculate_luksan15_derivative_factors(x)
    return _create_jac_with_overlapping_blocks(
        outer[:, :, np.newaxis] * inner[:, np.newaxis, :], dim_in=len(x)
    )


def _luksan15_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    outer, inner = _calculate_luksan15_derivative_factors(x)
    weights = (_luksan15(x).reshape(-1, 4) * outer).sum(axis=1, keepdims=True)
    return 2 * _sum_overlapping_blocks(weights * inner, dim_in=len(x))


def _calculate_luksan15_derivative_factors(
    x: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate factors whose products are the derivatives of the residuals.

    Each block of four residuals depends on four neighboring parameters via the product
    of their powers. The derivatives are only defined if no parameter is zero.

    Args:
        x: The parameters.

    Returns:
        - Array of shape (n_blocks, 4) with one factor for each residual.
        - Array of shape (n_blocks, 4) with one factor for each parameter.

    """
    blocks = _get_overlapping_blocks(x)
    powers = np.arange(1, 5)
    product = np.abs((blocks**powers).prod(axis=1, keepdims=True))
    j = np.arange(1, 5)
    outer = np.zeros(blocks.shape)
    for p in range(1, 4):
        outer -= p / j**2 * product ** (1 / (p * j))
    return outer, powers / blocks


def _get_overlapping_blocks(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Get the blocks of four neighboring parameters that start at every second one.

    Args:
        x: The parameters.

    Returns:
        Array of shape (n_blocks, 4).

    """
    starts = np.arange(0, len(x) - 2, 2)
    return x[starts.reshape(-1, 1) + np.arange(4)]


def _create_jac_with_overlapping_blocks(
    derivatives: NDArray[np.float64], dim_in: int
) -> NDArray[np.float64]:
    """Create the jacobian if each block of parameters affects four residuals.

    Args:
        derivatives: The derivatives of the four residuals of each block with respect
            to the four parameters of the block, shape (n_blocks, 4, 4).
        dim_in: The number of parameters.

    Returns:
        The jacobian, shape (4 * n_blocks, dim_in).

    """
    n_blocks = len(derivatives)
    jac = np.zeros((4 * n_blocks, dim_in))
    for block in range(n_blocks):
        jac[4 * block : 4 * block + 4, 2 * block : 2 * block + 4] = derivatives[block]
    return jac


def _sum_overlapping_blocks(
    values: NDArray[np.float64], dim_in: int
) -> NDArray[np.float64]:
    """Add up the values that belong to the same parameter in different blocks.

    Args:
        values: One value for each parameter of each block, shape (n_blocks, 4).
        dim_in: The number of parameters.

    Returns:
        The sums, shape (dim_in,).

    """
    starts = np.arange(0, dim_in - 2, 2)
    out = np.zeros(dim_in)
    for k in range(4):
        out[starts + k] += values[:, k]
    return out


@mark.least_squares
@dataclass(frozen=True)
class Luksan16(BenchmarkFunction):
    """The LUKSAN16 function from the CUTEst collection.

    Source: Problem 16 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN16.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN16.SIF>`_

    """

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan16(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan16_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan16_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 4 and n_params % 2 == 0


def _luksan16(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    dim_out = (dim_in - 2) * 2
    temp = np.zeros((dim_out, 3), dtype=np.float64)
    y = np.tile([35.8, 11.2, 6.2, 4.4], dim_out // 4)

    for p in range(1, 4):
        k = 0
        for i in range(0, dim_in - 2, 2):
            for j in range(1, 5):
                temp[k, p - 1] = (p**2 / j) * np.exp(
                    (x[i] + 2 * x[i + 1] + 3 * x[i + 2] + 4 * x[i + 3]) * (1 / (p * j))
                )
                k += 1

    fvec = y - np.sum(temp, axis=1)

    return fvec


def _luksan16_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    outer = _calculate_luksan16_outer_derivative(x)
    return _create_jac_with_overlapping_blocks(
        outer[:, :, np.newaxis] * np.arange(1, 5), dim_in=len(x)
    )


def _luksan16_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    outer = _calculate_luksan16_outer_derivative(x)
    weights = (_luksan16(x).reshape(-1, 4) * outer).sum(axis=1, keepdims=True)
    return 2 * _sum_overlapping_blocks(weights * np.arange(1, 5), dim_in=len(x))


def _calculate_luksan16_outer_derivative(
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the derivatives with respect to the weighted sums of the parameters.

    Each block of four residuals depends on four neighboring parameters via their sum
    with the weights 1, 2, 3 and 4.

    Args:
        x: The parameters.

    Returns:
        The derivatives of the residuals, shape (n_blocks, 4).

    """
    weighted_sum = (_get_overlapping_blocks(x) @ np.arange(1, 5)).reshape(-1, 1)
    j = np.arange(1, 5)
    out = np.zeros((len(weighted_sum), 4))
    for p in range(1, 4):
        out -= p / j**2 * np.exp(weighted_sum / (p * j))
    return out


@mark.least_squares
@dataclass(frozen=True)
class Luksan17(BenchmarkFunction):
    """The LUKSAN17 function from the CUTEst collection.

    Source: Problem 17 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN17.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN17.SIF>`_

    """

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan17(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan17_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan17_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 4 and n_params % 2 == 0


def _luksan17(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    dim_out = (dim_in - 2) * 2
    temp = np.zeros((dim_out, 4), dtype=np.float64)
    y = np.tile([30.6, 72.2, 124.4, 187.4], dim_out // 4)

    for q in range(1, 5):
        k = 0
        for i in range(-1, dim_in - 4, 2):
            for j in range(1, 5):
                temp[k, q - 1] += -j * q**2 * np.sin(x[i + q]) + j**2 * q * np.cos(
                    x[i + q]
                )
                k += 1

    fvec = y - np.sum(temp, axis=1)

    return fvec


def _luksan17_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return _create_jac_with_overlapping_blocks(
        _calculate_luksan17_derivatives(x), dim_in=len(x)
    )


def _luksan17_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _luksan17(x).reshape(-1, 4, 1)
    values = (fvec * _calculate_luksan17_derivatives(x)).sum(axis=1)
    return 2 * _sum_overlapping_blocks(values, dim_in=len(x))


def _calculate_luksan17_derivatives(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivatives of each block of residuals.

    Args:
        x: The parameters.

    Returns:
        The derivatives of the four residuals of each block with respect to the four
        parameters of the block, shape (n_blocks, 4, 4).

    """
    blocks = _get_overlapping_blocks(x)[:, np.newaxis, :]
    j = np.arange(1, 5).reshape(-1, 1)
    q = np.arange(1, 5)
    return j * q**2 * np.cos(blocks) + j**2 * q * np.sin(blocks)


@mark.least_squares
@dataclass(frozen=True)
class Luksan21(BenchmarkFunction):
    """The LUKSAN21 function from the CUTEst collection.

    Source: Problem 21 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN21.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN21.SIF>`_

    """

    differentiable = True
    convex = False
    # The jacobian is invertible at all parameters. Therefore, the gradient can only be
    # zero where all residuals are zero.
    multimodal = False
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan21(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan21_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan21_gradient
        return None


def _luksan21(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_out = len(x)
    h = 1 / (dim_out + 1)
    fvec = np.zeros(dim_out, dtype=np.float64)

    fvec[0] = 2 * x[0] + 0.5 * h**2 * (x[0] + h + 1) ** 3 - x[1] + 1
    for i in range(1, dim_out - 1):
        fvec[i] = (
            2 * x[i]
            + 0.5 * h**2 * (x[i] + h * (i + 1) + 1) ** 3
            - x[i - 1]
            - x[i + 1]
            + 1
        )
    fvec[-1] = 2 * x[-1] + 0.5 * h**2 * (x[-1] + h * dim_out + 1) ** 3 - x[-2] + 1

    return fvec


def _luksan21_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    return _create_tridiagonal_matrix(
        lower=-1, diagonal=_calculate_luksan21_jac_diagonal(x), upper=-1, dim=dim_in
    )


def _luksan21_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _luksan21(x)
    gradient = _calculate_luksan21_jac_diagonal(x) * fvec
    gradient[1:] -= fvec[:-1]
    gradient[:-1] -= fvec[1:]
    return 2 * gradient


def _calculate_luksan21_jac_diagonal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivative of each residual with respect to its own parameter."""
    h = 1 / (len(x) + 1)
    i = np.arange(1, len(x) + 1)
    return 2 + 1.5 * h**2 * (x + i * h + 1) ** 2


def _create_tridiagonal_matrix(
    lower: float | NDArray[np.float64],
    diagonal: float | NDArray[np.float64],
    upper: float | NDArray[np.float64],
    dim: int,
) -> NDArray[np.float64]:
    """Create a matrix that is zero except for three diagonals.

    Args:
        lower: Entries below the diagonal. A number or an array of shape (dim - 1,).
        diagonal: Entries on the diagonal. A number or an array of shape (dim,).
        upper: Entries above the diagonal. A number or an array of shape (dim - 1,).
        dim: The number of rows and columns.

    Returns:
        The matrix, shape (dim, dim).

    """
    i = np.arange(dim)
    out = np.zeros((dim, dim))
    out[i[1:], i[:-1]] = lower
    out[i, i] = diagonal
    out[i[:-1], i[1:]] = upper
    return out


@mark.least_squares
@dataclass(frozen=True)
class Luksan22(BenchmarkFunction):
    """The LUKSAN22 function from the CUTEst collection.

    Source: Problem 22 in Luksan (1996). Original definition in CUTEst:

    - `LUKSAN22.SIF <https://bitbucket.org/optrove/sif/src/master/LUKSAN22.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 873.9 and points with very
    # large parameters and values below 840.
    multimodal = True
    min_n_params = 3

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _luksan22(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _luksan22_jac
        if solver_type == AggregationLevel.SCALAR:
            return _luksan22_gradient
        return None


def _luksan22(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_out = 2 * len(x) - 2
    fvec = np.zeros(dim_out)
    fvec[0] = x[0] - 1
    fvec[1:-1:2] = 10 * (x[:-2] ** 2 - x[1:-1])
    fvec[2:-1:2] = 2 * np.exp(-((x[:-2] - x[1:-1]) ** 2)) + np.exp(
        -2 * (x[1:-1] - x[2:]) ** 2
    )
    fvec[-1] = 10 * (x[-2] ** 2 - x[-1])
    return fvec


def _luksan22_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    i = np.arange(dim_in - 2)
    diff_1 = x[:-2] - x[1:-1]
    diff_2 = x[1:-1] - x[2:]
    temp_1 = 4 * diff_1 * np.exp(-(diff_1**2))
    temp_2 = 4 * diff_2 * np.exp(-2 * diff_2**2)
    jac = np.zeros((2 * dim_in - 2, dim_in))
    jac[0, 0] = 1
    jac[2 * i + 1, i] = 20 * x[:-2]
    jac[2 * i + 1, i + 1] = -10
    jac[2 * i + 2, i] = -temp_1
    jac[2 * i + 2, i + 1] = temp_1 - temp_2
    jac[2 * i + 2, i + 2] = temp_2
    jac[-1, -2] = 20 * x[-2]
    jac[-1, -1] = -10
    return jac


def _luksan22_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _luksan22(x)
    odd, even = fvec[1:-1:2], fvec[2:-1:2]
    diff_1 = x[:-2] - x[1:-1]
    diff_2 = x[1:-1] - x[2:]
    temp_1 = 4 * diff_1 * np.exp(-(diff_1**2)) * even
    temp_2 = 4 * diff_2 * np.exp(-2 * diff_2**2) * even
    gradient = np.zeros(len(x))
    gradient[0] = fvec[0]
    gradient[:-2] += 20 * x[:-2] * odd - temp_1
    gradient[1:-1] += -10 * odd + temp_1 - temp_2
    gradient[2:] += temp_2
    gradient[-2] += 20 * x[-2] * fvec[-1]
    gradient[-1] -= 10 * fvec[-1]
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Morebvne(BenchmarkFunction):
    """The MOREBVNE function from the CUTEst collection.

    Source: Problem 28 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `MOREBVNE.SIF <https://bitbucket.org/optrove/sif/src/master/MOREBVNE.SIF>`_

    """

    differentiable = True
    convex = False
    # The jacobian is invertible at all parameters. Therefore, the gradient can only be
    # zero where all residuals are zero.
    multimodal = False
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _morebvne(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _morebvne_jac
        if solver_type == AggregationLevel.SCALAR:
            return _morebvne_gradient
        return None


def _morebvne(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    h = 1 / (dim_in + 1)
    i = np.arange(1, dim_in + 1)
    fvec = np.zeros(dim_in)

    fvec[0] = 2 * x[0] - x[1] + h**2 / 2 * (x[0] + i[0] * h + 1) ** 3
    fvec[1:-1] = (
        2 * x[1:-1] - x[:-2] - x[2:] + h**2 / 2 * (x[1:-1] + i[1:-1] * h + 1) ** 3
    )
    fvec[-1] = 2 * x[-1] - x[-2] + h**2 / 2 * (x[-1] + i[-1] * h + 1) ** 3

    return fvec


def _morebvne_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    diagonal = _calculate_morebvne_jac_diagonal(x)
    return _create_tridiagonal_matrix(-1, diagonal, -1, dim=len(x))


def _morebvne_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _morebvne(x)
    gradient = _calculate_morebvne_jac_diagonal(x) * fvec
    gradient[1:] -= fvec[:-1]
    gradient[:-1] -= fvec[1:]
    return 2 * gradient


def _calculate_morebvne_jac_diagonal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivative of each residual with respect to its own parameter."""
    h = 1 / (len(x) + 1)
    i = np.arange(1, len(x) + 1)
    return 2 + 1.5 * h**2 * (x + i * h + 1) ** 2


@mark.least_squares
@dataclass(frozen=True)
class Flosp2(BenchmarkFunction):
    """The FLOSP2 function from the CUTEst collection.

    Source: Problem SP2 in Shadid (1989). Original definition in CUTEst:

    - `FLOSP2HH.SIF <https://bitbucket.org/optrove/sif/src/master/FLOSP2HH.SIF>`_
    - `FLOSP2HL.SIF <https://bitbucket.org/optrove/sif/src/master/FLOSP2HL.SIF>`_
    - `FLOSP2HM.SIF <https://bitbucket.org/optrove/sif/src/master/FLOSP2HM.SIF>`_
    - `FLOSP2TH.SIF <https://bitbucket.org/optrove/sif/src/master/FLOSP2TH.SIF>`_
    - `FLOSP2TL.SIF <https://bitbucket.org/optrove/sif/src/master/FLOSP2TL.SIF>`_
    - `FLOSP2TM.SIF <https://bitbucket.org/optrove/sif/src/master/FLOSP2TM.SIF>`_

    """

    a: tuple[float, float, float]
    """Boundary condition of the temperature at the upper boundary. The first entry
    times the derivative plus the second entry times the temperature is the third
    entry."""

    b: tuple[float, float, float]
    """Boundary condition of the temperature at the lower boundary, in the same format
    as ``a``."""

    ra: float = 1.0e7
    """The Rayleigh number."""

    differentiable = True
    convex = False
    min_n_params = 59
    max_n_params = 59

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _flosp2(
            x,
            a=np.array(self.a, dtype=np.float64),
            b=np.array(self.b, dtype=np.float64),
            ra=self.ra,
        )

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(
                _flosp2_jac,
                a=np.array(self.a, dtype=np.float64),
                b=np.array(self.b, dtype=np.float64),
                ra=self.ra,
            )
        if solver_type == AggregationLevel.SCALAR:
            return partial(
                _flosp2_gradient,
                a=np.array(self.a, dtype=np.float64),
                b=np.array(self.b, dtype=np.float64),
                ra=self.ra,
            )
        return None


@njit
def _flosp2(
    x: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64], ra: float
) -> NDArray[np.float64]:
    n = 5
    xvec = np.ones((3, n, n), dtype=np.float64)
    xvec[0] = x[: n**2].reshape(n, n)
    xvec[1] = x[n**2 : 2 * n**2].reshape(n, n)
    xvec[2, 1:-1, 1:-1] = x[2 * n**2 :].reshape(n - 2, n - 2)

    h = 1 / 2
    ax = 1.0
    axx = ax**2
    theta = 0.5 * np.pi
    pi1 = -0.5 * ax * ra * np.cos(theta)
    pi2 = 0.5 * ax * ra * np.sin(theta)

    fvec = np.empty(59, dtype=np.float64)

    temp = np.empty((n - 2, n - 2, n - 2), dtype=np.float64)
    for j in range(1, n - 1):
        for i in range(1, n - 1):
            temp[0, i - 1, j - 1] = (
                xvec[0, i, j] * -2 * (1 / h) ** 2
                + xvec[0, i + 1, j] * (1 / h) ** 2
                + xvec[0, i - 1, j] * (1 / h) ** 2
                + xvec[0, i, j] * -2 * axx * (1 / h) ** 2
                + xvec[0, i, j + 1] * axx * (1 / h) ** 2
                + xvec[0, i, j - 1] * ax * (1 / h) ** 2
                + xvec[1, i + 1, j] * -pi1 / (2 * h)
                + xvec[1, i - 1, j] * pi1 / (2 * h)
                + xvec[1, i, j + 1] * -pi2 / (2 * h)
                + xvec[1, i, j - 1] * pi2 / (2 * h)
            )

            temp[1, i - 1, j - 1] = (
                xvec[2, i, j] * -2 * (1 / h) ** 2
                + xvec[2, i + 1, j] * (1 / h) ** 2
                + xvec[2, i - 1, j] * (1 / h) ** 2
                + xvec[2, i, j] * -2 * axx * (1 / h) ** 2
                + xvec[2, i, j + 1] * axx * (1 / h) ** 2
                + xvec[2, i, j - 1] * axx * (1 / h) ** 2
                + xvec[0, i, j] * axx * 0.25
            )

            temp[2, i - 1, j - 1] = (
                xvec[1, i, j] * -2 * (1 / h) ** 2
                + xvec[1, i + 1, j] * (1 / h) ** 2
                + xvec[1, i - 1, j] * (1 / h) ** 2
                + xvec[1, i, j] * -2 * axx * (1 / h) ** 2
                + xvec[1, i, j + 1] * axx * (1 / h) ** 2
                + xvec[1, i, j - 1] * axx * (1 / h) ** 2
                - 0.25
                * ax
                * (1 / h) ** 2
                * (xvec[2, i, j + 1] - xvec[2, i, j - 1])
                * (xvec[1, i + 1, j] - xvec[1, i - 1, j])
                + 0.25
                * ax
                * (1 / h) ** 2
                * (xvec[2, i + 1, j] - xvec[2, i - 1, j])
                * (xvec[1, i, j + 1] - xvec[1, i, j - 1])
            )
    fvec[:27] = temp.flatten()

    temp = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        temp[k, -1] = -a[2]
        temp[k, 0] = -b[2]
        temp[0, k] = 0
    temp[-1, -1] = 0

    for k in range(n):
        temp[k, -1] += (
            xvec[1, k, -1] * 2 * a[0] * (1 / h)
            + xvec[1, k, -2] * -2 * a[0] * (1 / h)
            + xvec[1, k, -1] * a[1]
        )
        temp[k, 0] += (
            xvec[1, k, 1] * 2 * b[0] * (1 / h)
            + xvec[1, k, 0] * -2 * b[0] * (1 / h)
            + xvec[1, k, 0] * b[1]
        )
        temp[-1, k] += xvec[1, -1, k] * 2 * (1 / (ax * h)) + xvec[1, -2, k] * -2 * (
            1 / (ax * h)
        )
        temp[0, k] += xvec[1, 1, k] * 2 * (1 / (ax * h)) + xvec[1, 0, k] * -2 * (
            1 / (ax * h)
        )

    fvec[27:32] = temp[0]
    fvec[32:37] = temp[-1]
    fvec[37:40] = temp[1:-1, 0]
    fvec[40:43] = temp[1:-1, -1]

    temp = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        temp[k, -1] += xvec[2, k, -1] * -2 * (1 / h) + xvec[2, k, -2] * 2 * (1 / h)
        temp[k, 0] += xvec[2, k, 1] * 2 * (1 / h) + xvec[2, k, 0] * -2 * (1 / h)
        temp[-1, k] += xvec[2, -1, k] * -2 * (1 / (ax * h)) + xvec[2, -2, k] * 2 * (
            1 / (ax * h)
        )
        temp[0, k] += xvec[2, 1, k] * 2 * (1 / (ax * h)) + xvec[2, 0, k] * -2 * (
            1 / (ax * h)
        )

    fvec[43:48] = temp[0]
    fvec[48:53] = temp[-1]
    fvec[53:56] = temp[1:-1, 0]
    fvec[56:] = temp[1:-1, -1]

    return fvec


def _flosp2_jac(
    x: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64], ra: float
) -> NDArray[np.float64]:
    n = 5
    dim_in = len(x)
    inverse_h = 2.0
    theta = 0.5 * np.pi
    pi1 = -0.5 * ra * np.cos(theta)
    pi2 = 0.5 * ra * np.sin(theta)

    # The parameters are three functions on a grid. ``index`` contains the position of
    # each grid point in x. The boundary of the third function is fixed. The derivatives
    # with respect to those points are collected in an additional last column that is
    # dropped in the end.
    index = np.full((3, n, n), dim_in)
    index[:2] = np.arange(2 * n**2).reshape(2, n, n)
    index[2, 1:-1, 1:-1] = np.arange(2 * n**2, dim_in).reshape(n - 2, n - 2)
    values = np.append(x, 1.0)[index]
    jac = np.zeros((59, dim_in + 1))

    # residuals at the interior grid points
    i, j = (arr.flatten() for arr in np.meshgrid([1, 2, 3], [1, 2, 3], indexing="ij"))
    rows = np.arange(27).reshape(3, 9)
    for equation, function in [(0, 0), (1, 2), (2, 1)]:
        jac[rows[equation], index[function, i, j]] -= 4 * inverse_h**2
        for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            jac[rows[equation], index[function, i + di, j + dj]] += inverse_h**2

    jac[rows[0], index[1, i + 1, j]] -= pi1 * inverse_h / 2
    jac[rows[0], index[1, i - 1, j]] += pi1 * inverse_h / 2
    jac[rows[0], index[1, i, j + 1]] -= pi2 * inverse_h / 2
    jac[rows[0], index[1, i, j - 1]] += pi2 * inverse_h / 2
    jac[rows[1], index[0, i, j]] += 0.25

    temp = 0.25 * inverse_h**2
    for first, second in [(1, 2), (2, 1)]:
        diff_i = values[second, i + 1, j] - values[second, i - 1, j]
        diff_j = values[second, i, j + 1] - values[second, i, j - 1]
        sign = 1 if first == 1 else -1
        jac[rows[2], index[first, i, j + 1]] += sign * temp * diff_i
        jac[rows[2], index[first, i, j - 1]] -= sign * temp * diff_i
        jac[rows[2], index[first, i + 1, j]] -= sign * temp * diff_j
        jac[rows[2], index[first, i - 1, j]] += sign * temp * diff_j

    # residuals at the boundary; residuals at the corners have two parts
    boundary = np.zeros((n, n), dtype=np.int64)
    boundary[0] = np.arange(27, 32)
    boundary[-1] = np.arange(32, 37)
    boundary[1:-1, 0] = np.arange(37, 40)
    boundary[1:-1, -1] = np.arange(40, 43)

    slope = 2 * inverse_h
    jac[boundary[:, -1], index[1, :, -1]] += slope * a[0] + a[1]
    jac[boundary[:, -1], index[1, :, -2]] -= slope * a[0]
    jac[boundary[:, 0], index[1, :, 1]] += slope * b[0]
    jac[boundary[:, 0], index[1, :, 0]] += b[1] - slope * b[0]
    jac[boundary[-1], index[1, -1]] += slope
    jac[boundary[-1], index[1, -2]] -= slope
    jac[boundary[0], index[1, 1]] += slope
    jac[boundary[0], index[1, 0]] -= slope

    boundary = boundary + 16
    jac[boundary[:, -1], index[2, :, -2]] += slope
    jac[boundary[:, -1], index[2, :, -1]] -= slope
    jac[boundary[:, 0], index[2, :, 1]] += slope
    jac[boundary[:, 0], index[2, :, 0]] -= slope
    jac[boundary[-1], index[2, -2]] += slope
    jac[boundary[-1], index[2, -1]] -= slope
    jac[boundary[0], index[2, 1]] += slope
    jac[boundary[0], index[2, 0]] -= slope

    return jac[:, :-1]


def _flosp2_gradient(
    x: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64], ra: float
) -> NDArray[np.float64]:
    return 2 * _flosp2(x, a=a, b=b, ra=ra) @ _flosp2_jac(x, a=a, b=b, ra=ra)


@mark.least_squares
@dataclass(frozen=True)
class Oscigrne(BenchmarkFunction):
    """The OSCIGRNE function from the CUTEst collection.

    Source: Defined in CUTEst, based on a problem by Nesterov. Original definition in
    CUTEst:

    - `OSCIGRNE.SIF <https://bitbucket.org/optrove/sif/src/master/OSCIGRNE.SIF>`_

    According to CUTEst, the residuals are the gradient of the "oscillating path"
    function by Nesterov. However, the factor of the second term in each residual is
    ``-4 * rho`` in CUTEst and here, whereas it is ``-8 * rho`` in the gradient. Both
    versions have the same solution.

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 285582; the global
    # minimum is zero.
    multimodal = True
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _oscigrne(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _oscigrne_jac
        if solver_type == AggregationLevel.SCALAR:
            return _oscigrne_gradient
        return None


def _oscigrne(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    rho = 500

    fvec = np.zeros(dim_in)
    fvec[0] = 0.5 * x[0] - 0.5 - 4 * rho * (x[1] - 2.0 * x[0] ** 2 + 1.0) * x[0]
    fvec[1:-1] = (
        2 * rho * (x[1:-1] - 2.0 * x[:-2] ** 2 + 1.0)
        - 4 * rho * (x[2:] - 2.0 * x[1:-1] ** 2 + 1.0) * x[1:-1]
    )
    fvec[-1] = 2 * rho * (x[-1] - 2.0 * x[-2] ** 2 + 1.0)

    return fvec


def _oscigrne_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rho = 500
    return _create_tridiagonal_matrix(
        lower=-8 * rho * x[:-1],
        diagonal=_calculate_oscigrne_jac_diagonal(x),
        upper=-4 * rho * x[:-1],
        dim=len(x),
    )


def _oscigrne_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rho = 500
    fvec = _oscigrne(x)
    gradient = _calculate_oscigrne_jac_diagonal(x) * fvec
    gradient[:-1] -= 8 * rho * x[:-1] * fvec[1:]
    gradient[1:] -= 4 * rho * x[:-1] * fvec[:-1]
    return 2 * gradient


def _calculate_oscigrne_jac_diagonal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivative of each residual with respect to its own parameter."""
    rho = 500
    diagonal = np.full(len(x), 2.0 * rho)
    diagonal[0] = 0.5
    diagonal[:-1] -= 4 * rho * (x[1:] - 6 * x[:-1] ** 2 + 1)
    return diagonal


@mark.least_squares
@dataclass(frozen=True)
class Spmsqrt(BenchmarkFunction):
    """The SPMSQRT function from the CUTEst collection.

    Source: Problem 151 in Buckley (1989). Original definition in CUTEst:

    - `SPMSQRT.SIF <https://bitbucket.org/optrove/sif/src/master/SPMSQRT.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 4.34; the global minimum
    # is zero.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _spmsqrt(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _spmsqrt_jac
        if solver_type == AggregationLevel.SCALAR:
            return _spmsqrt_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 10 and (n_params + 2) % 3 == 0


def _spmsqrt(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rows, columns = _get_spmsqrt_positions(len(x))
    dim = rows[-1] + 1
    xmat = np.zeros((dim, dim))
    xmat[rows, columns] = x
    root = np.zeros((dim, dim))
    root[rows, columns] = np.sin(np.arange(1, len(x) + 1) ** 2)
    return (xmat @ xmat - root @ root)[_is_in_spmsqrt_band(dim)]


def _spmsqrt_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rows, columns = _get_spmsqrt_positions(len(x))
    dim = rows[-1] + 1
    xmat = np.zeros((dim, dim))
    xmat[rows, columns] = x
    jac = _calculate_jac_of_matrix_products(xmat, xmat, rows, columns)
    return jac[_is_in_spmsqrt_band(dim).flatten()]


def _spmsqrt_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rows, columns = _get_spmsqrt_positions(len(x))
    dim = rows[-1] + 1
    xmat = np.zeros((dim, dim))
    xmat[rows, columns] = x
    fmat = np.zeros((dim, dim))
    fmat[_is_in_spmsqrt_band(dim)] = _spmsqrt(x)
    return 2 * (fmat @ xmat.T + xmat.T @ fmat)[rows, columns]


def _is_in_spmsqrt_band(dim: int) -> NDArray[np.bool_]:
    """Check which entries of the square of a tridiagonal matrix can be nonzero."""
    rows, columns = np.indices((dim, dim))
    return np.abs(rows - columns) <= 2


def _get_spmsqrt_positions(
    dim_in: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Get the row and column of each parameter in the tridiagonal matrix."""
    i = np.arange(dim_in)
    return (i + 1) // 3, i // 3 + (i % 3 == 1)


def _calculate_jac_of_matrix_products(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    rows: NDArray[np.int64],
    columns: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Calculate the derivative of ``X @ right + left @ X`` with respect to X.

    With ``left = right = X`` this is the derivative of ``X @ X``.

    Args:
        left: Array of shape (m, m).
        right: Array of shape (m, m).
        rows: The rows of the entries of X that are parameters, shape (n_params,).
        columns: The columns of the entries of X that are parameters, shape (n_params,).

    Returns:
        The derivative of the flattened result, shape (m**2, n_params).

    """
    dim = len(left)
    params = np.arange(len(rows))
    jac = np.zeros((dim, dim, len(rows)))
    jac[rows, :, params] += right[columns]
    jac[:, columns, params] += left[:, rows]
    return jac.reshape(dim**2, len(rows))


@mark.least_squares
@dataclass(frozen=True)
class Semicon2(BenchmarkFunction):
    """The SEMICON2 function from the CUTEst collection.

    Source: Problem 10 in More (1989). Original definition in CUTEst:

    - `SEMICON2.SIF <https://bitbucket.org/optrove/sif/src/master/SEMICON2.SIF>`_
    - `SEMICN2U.SIF <https://bitbucket.org/optrove/sif/src/master/SEMICN2U.SIF>`_

    """

    differentiable = True
    convex = False
    # The jacobian is invertible at all parameters. Therefore, the gradient can only be
    # zero where all residuals are zero.
    multimodal = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _semicon2(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _semicon2_jac
        if solver_type == AggregationLevel.SCALAR:
            return _semicon2_gradient
        return None


def _semicon2(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = len(x) // 1
    ln = 9 * n // 10

    lambda_ = 0.2
    a = -0.00009
    b = 0.00001
    ua = 0.0
    ub = 700.0
    ca = 1e12
    cb = 1e13
    beta = 40.0

    h = (b - a) / (n + 1)
    lb = lambda_ * beta
    lua = lambda_ * ua
    lub = lambda_ * ub

    xvec = np.zeros(n + 2, dtype=np.float64)
    xvec[0] = lua
    xvec[1:-1] = x
    xvec[-1] = lub

    fvec = np.zeros(n, dtype=np.float64)
    for i in range(1, ln + 1):
        fvec[i - 1] = (
            xvec[i - 1]
            - 2 * xvec[i]
            + xvec[i + 1]
            + lambda_ * (h**2) * ca * np.exp(-lb * (xvec[i] - lua))
            - lambda_ * (h**2) * cb * np.exp(lb * (xvec[i] - lub))
            - lambda_ * (h**2) * ca
        )
    for i in range(ln + 1, n + 1):
        fvec[i - 1] = (
            xvec[i - 1]
            - 2 * xvec[i]
            + xvec[i + 1]
            - lambda_ * (h**2) * cb * np.exp(lb * (xvec[i] - lub))
            + lambda_ * (h**2) * ca * np.exp(-lb * (xvec[i] - lua))
            + lambda_ * (h**2) * cb
        )

    return fvec


def _semicon2_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    diagonal = _calculate_semicon2_jac_diagonal(x)
    return _create_tridiagonal_matrix(1, diagonal, 1, dim=len(x))


def _semicon2_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _semicon2(x)
    gradient = _calculate_semicon2_jac_diagonal(x) * fvec
    gradient[1:] += fvec[:-1]
    gradient[:-1] += fvec[1:]
    return 2 * gradient


def _calculate_semicon2_jac_diagonal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivative of each residual with respect to its own parameter."""
    lambda_ = 0.2
    lb = lambda_ * 40.0
    lub = lambda_ * 700.0
    h = (0.00001 + 0.00009) / (len(x) + 1)
    temp = 1e12 * np.exp(-lb * x) + 1e13 * np.exp(lb * (x - lub))
    return -2 - lambda_ * h**2 * lb * temp


@mark.least_squares
@dataclass(frozen=True)
class Qr3d(BenchmarkFunction):
    """The QR3D function from the CUTEst collection.

    Source: Private communication by Toint, defined in CUTEst. Original definition in
    CUTEst:

    - `QR3D.SIF <https://bitbucket.org/optrove/sif/src/master/QR3D.SIF>`_

    """

    m: int = 5
    """The number of rows and columns of the matrices Q and R."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _qr3d(x, m=self.m)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_qr3d_jac, m=self.m)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_qr3d_gradient, m=self.m)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params == self.m**2 + self.m * (self.m + 1) // 2


def _qr3d(x: NDArray[np.float64], m: int) -> NDArray[np.float64]:
    q = x[: m**2].reshape(m, m)
    r = np.zeros((m, m), dtype=np.float64)
    r[np.triu_indices_from(r)] = x[m**2 :]

    a = (
        np.diag((1 - np.arange(2, m + 1)) / m, -1)
        + np.diag(2 * np.arange(1, m + 1) / m, 0)
        + np.diag((1 - np.arange(1, m)) / m, 1)
    )
    a[0, 1] = 0
    a[-1, -2] = (1 - m) / m
    a[-1, -1] = 2 * m

    omat = np.zeros((m, m), dtype=np.float64)  # triu
    fmat = np.zeros((m, m), dtype=np.float64)

    for i in range(m):
        for j in range(i, m):
            for k in range(m):
                omat[i, j] += q[i, k] * q[j, k]

    for i in range(m):
        for j in range(m):
            for k in range(j + 1):
                fmat[i, j] += q[i, k] * r[k, j]

    for i in range(m):
        omat[i, i] -= 1
    fmat[0, 0] -= a[0, 0]
    fmat[0, 1] -= a[0, 1]
    for i in range(1, m - 1):
        fmat[i, i - 1] -= a[i, i - 1]
        fmat[i, i] -= a[i, i]
        fmat[i, i + 1] -= a[i, i + 1]
    fmat[-1, -2] -= a[-1, -2]
    fmat[-1, -1] -= a[-1, -1]

    return np.concatenate((omat[np.triu_indices_from(omat)].flatten(), fmat.flatten()))


def _qr3d_jac(x: NDArray[np.float64], m: int) -> NDArray[np.float64]:
    rows, columns = np.triu_indices(m)
    return _calculate_jac_of_qr_decomposition(x, m, rows, columns)


def _qr3d_gradient(x: NDArray[np.float64], m: int) -> NDArray[np.float64]:
    rows, columns = np.triu_indices(m)
    return _calculate_gradient_of_qr_decomposition(x, _qr3d(x, m=m), m, rows, columns)


def _calculate_jac_of_qr_decomposition(
    x: NDArray[np.float64],
    m: int,
    rows: NDArray[np.int64],
    columns: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Calculate the jacobian of the residuals of a QR decomposition.

    The residuals are the upper triangle of ``Q @ Q.T`` and all entries of ``Q @ R``,
    both up to a constant.

    Args:
        x: The parameters. The first m**2 are the entries of Q, the others those entries
            of R that are not fixed at zero.
        m: The number of rows and columns of Q and R.
        rows: The rows of the parameters in R.
        columns: The columns of the parameters in R.

    Returns:
        The jacobian, shape (m * (m + 1) / 2 + m**2, n_params).

    """
    q = x[: m**2].reshape(m, m)
    r = np.zeros((m, m))
    r[rows, columns] = x[m**2 :]
    identity = np.eye(m)

    # dimensions: row and column of the product, row and column of the matrix
    qq_wrt_q = np.einsum("ia,jb->ijab", identity, q)
    qq_wrt_q = qq_wrt_q + qq_wrt_q.transpose(1, 0, 2, 3)
    qr_wrt_q = np.einsum("ia,bj->ijab", identity, r)
    qr_wrt_r = np.einsum("ia,jb->ijab", q, identity)

    upper = np.triu_indices(m)
    n_orthogonality = len(upper[0])
    jac = np.zeros((n_orthogonality + m**2, len(x)))
    jac[:n_orthogonality, : m**2] = qq_wrt_q[upper].reshape(n_orthogonality, m**2)
    jac[n_orthogonality:, : m**2] = qr_wrt_q.reshape(m**2, m**2)
    jac[n_orthogonality:, m**2 :] = qr_wrt_r[:, :, rows, columns].reshape(m**2, -1)
    return jac


def _calculate_gradient_of_qr_decomposition(
    x: NDArray[np.float64],
    fvec: NDArray[np.float64],
    m: int,
    rows: NDArray[np.int64],
    columns: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Calculate the gradient of the sum of squares of a QR decomposition.

    Args:
        x: See ``_calculate_jac_of_qr_decomposition``.
        fvec: The residuals at x.
        m: See ``_calculate_jac_of_qr_decomposition``.
        rows: See ``_calculate_jac_of_qr_decomposition``.
        columns: See ``_calculate_jac_of_qr_decomposition``.

    Returns:
        The gradient, shape (n_params,).

    """
    q = x[: m**2].reshape(m, m)
    r = np.zeros((m, m))
    r[rows, columns] = x[m**2 :]
    omat = np.zeros((m, m))
    omat[np.triu_indices(m)] = fvec[: -(m**2)]
    fmat = fvec[-(m**2) :].reshape(m, m)
    wrt_q = (omat + omat.T) @ q + fmat @ r.T
    wrt_r = (q.T @ fmat)[rows, columns]
    return 2 * np.concatenate([wrt_q.flatten(), wrt_r])


@mark.least_squares
@dataclass(frozen=True)
class Qr3dbd(BenchmarkFunction):
    """The QR3DBD function from the CUTEst collection.

    Source: Private communication by Toint, defined in CUTEst. Original definition in
    CUTEst:

    - `QR3DBD.SIF <https://bitbucket.org/optrove/sif/src/master/QR3DBD.SIF>`_

    """

    differentiable = True
    convex = False
    min_n_params = 37
    max_n_params = 37

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _qr3dbd(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _qr3dbd_jac
        if solver_type == AggregationLevel.SCALAR:
            return _qr3dbd_gradient
        return None


def _qr3dbd(x: NDArray[np.float64]) -> NDArray[np.float64]:
    m = 5
    q = x[: m**2].reshape(m, m)
    r = np.zeros((m, m), dtype=np.float64)
    r[0, :-2] = x[m**2 : -9]
    r[1, 1:-1] = x[-9:-6]
    r[2, 2:] = x[-6:-3]
    r[3, 3:] = x[-3:-1]
    r[4, 4] = x[-1]

    a = (
        np.diag((1 - np.arange(2, m + 1)) / m, -1)
        + np.diag(2 * np.arange(1, m + 1) / m, 0)
        + np.diag((1 - np.arange(1, m)) / m, 1)
    )
    a[0, 1] = 0
    a[-1, -2] = (1 - m) / m
    a[-1, -1] = 2 * m

    omat = np.zeros((m, m), dtype=np.float64)  # triu
    fmat = np.zeros((m, m), dtype=np.float64)

    for i in range(m):
        for j in range(i, m):
            for k in range(m):
                omat[i, j] += q[i, k] * q[j, k]

    for i in range(m):
        fmat[i, 0] += q[i, 0] * r[0, 0]
        fmat[i, 1] += q[i, 0] * r[0, 1] + q[i, 1] * r[1, 1]
        for j in range(2, m):
            for k in range(j - 2, j + 1):
                fmat[i, j] += q[i, k] * r[k, j]

    for i in range(m):
        omat[i, i] -= 1
    fmat[0, 0] -= a[0, 0]
    fmat[0, 1] -= a[0, 1]
    for i in range(1, m - 1):
        fmat[i, i - 1] -= a[i, i - 1]
        fmat[i, i] -= a[i, i]
        fmat[i, i + 1] -= a[i, i + 1]
    fmat[-1, -2] -= a[-1, -2]
    fmat[-1, -1] -= a[-1, -1]

    return np.concatenate((omat[np.triu_indices_from(omat)].flatten(), fmat.flatten()))


def _qr3dbd_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rows, columns = _get_qr3dbd_positions()
    return _calculate_jac_of_qr_decomposition(x, 5, rows, columns)


def _qr3dbd_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    rows, columns = _get_qr3dbd_positions()
    return _calculate_gradient_of_qr_decomposition(x, _qr3dbd(x), 5, rows, columns)


def _get_qr3dbd_positions() -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Get the rows and columns of the parameters in the banded matrix R."""
    rows, columns = np.triu_indices(5)
    in_band = columns - rows <= 2
    return rows[in_band], columns[in_band]


@mark.least_squares
@dataclass(frozen=True, eq=False)
class Eigen(BenchmarkFunction):
    """The EIGEN function from the CUTEst collection.

    Source: An idea by Gould, defined in CUTEst. Original definition in CUTEst:

    - `EIGENA.SIF <https://bitbucket.org/optrove/sif/src/master/EIGENA.SIF>`_
    - `EIGENB.SIF <https://bitbucket.org/optrove/sif/src/master/EIGENB.SIF>`_

    """

    matrix: NDArray[np.float64]
    """The symmetric matrix whose eigendecomposition is searched, shape (m, m). The
    number of parameters is m * (m + 1)."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _eigen(x, matrix=self.matrix)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_eigen_jac, matrix=self.matrix)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_eigen_gradient, matrix=self.matrix)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params == len(self.matrix) * (len(self.matrix) + 1)


def _eigen(x: NDArray[np.float64], matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    dim = len(matrix)
    dvec = x[:dim]
    qmat = x[dim:].reshape(dim, dim)
    emat = qmat.T @ np.diag(dvec) @ qmat - matrix
    omat = qmat.T @ qmat - np.eye(dim)
    # Both matrices are symmetric.
    upper = np.triu_indices(dim)
    return np.concatenate((emat[upper], omat[upper]))


def _eigen_jac(
    x: NDArray[np.float64], matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    dim = len(matrix)
    dvec = x[:dim]
    qmat = x[dim:].reshape(dim, dim)
    scaled_qmat = dvec.reshape(-1, 1) * qmat
    rows, columns = np.triu_indices(dim)
    n_entries = len(rows)
    jac = np.zeros((2 * n_entries, len(x)))
    jac[:n_entries, :dim] = (qmat[:, rows] * qmat[:, columns]).T
    for offset, other in [(0, scaled_qmat), (n_entries, qmat)]:
        # The entry in row i and column j is a product of columns i and j of qmat.
        wrt_qmat = np.zeros((n_entries, dim, dim))
        entry = np.arange(n_entries)
        wrt_qmat[entry, :, rows] += other[:, columns].T
        wrt_qmat[entry, :, columns] += other[:, rows].T
        jac[offset : offset + n_entries, dim:] = wrt_qmat.reshape(n_entries, dim**2)
    return jac


def _eigen_gradient(
    x: NDArray[np.float64], matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    dim = len(matrix)
    dvec = x[:dim]
    qmat = x[dim:].reshape(dim, dim)
    emat, omat = np.zeros((2, dim, dim))
    upper = np.triu_indices(dim)
    emat[upper], omat[upper] = _eigen(x, matrix=matrix).reshape(2, -1)
    wrt_dvec = ((qmat @ emat) * qmat).sum(axis=1)
    wrt_qmat = dvec.reshape(-1, 1) * qmat @ (emat + emat.T) + qmat @ (omat + omat.T)
    return 2 * np.concatenate([wrt_dvec, wrt_qmat.flatten()])


@mark.least_squares
@dataclass(frozen=True)
class ExtendedPowellSingular(BenchmarkFunction):
    """The extended Powell singular function (POWELLSE in the CUTEst collection).

    Source: Problem 13 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `POWELLSE.SIF <https://bitbucket.org/optrove/sif/src/master/POWELLSE.SIF>`_

    """

    differentiable = True
    convex = True
    multimodal = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _extended_powell_singular(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _extended_powell_singular_jac
        if solver_type == AggregationLevel.SCALAR:
            return _extended_powell_singular_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 4 and n_params % 4 == 0


def _extended_powell_singular(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(dim_in)
    fvec[::4] = x[::4] + 10 * x[1::4]
    fvec[1::4] = 5 * (x[2::4] - x[3::4])
    fvec[2::4] = (x[1::4] - 2 * x[2::4]) ** 2
    fvec[3::4] = 10 * (x[0::4] - x[3::4]) ** 2
    return fvec


def _extended_powell_singular_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    i = np.arange(0, len(x), 4)
    temp_1 = 2 * (x[i + 1] - 2 * x[i + 2])
    temp_2 = 20 * (x[i] - x[i + 3])
    jac = np.zeros((len(x), len(x)))
    jac[i, i] = 1
    jac[i, i + 1] = 10
    jac[i + 1, i + 2] = 5
    jac[i + 1, i + 3] = -5
    jac[i + 2, i + 1] = temp_1
    jac[i + 2, i + 2] = -2 * temp_1
    jac[i + 3, i] = temp_2
    jac[i + 3, i + 3] = -temp_2
    return jac


def _extended_powell_singular_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    f0, f1, f2, f3 = _extended_powell_singular(x).reshape(-1, 4).T
    temp_1 = 2 * (x[1::4] - 2 * x[2::4]) * f2
    temp_2 = 20 * (x[::4] - x[3::4]) * f3
    gradient = np.zeros(len(x))
    gradient[::4] = f0 + temp_2
    gradient[1::4] = 10 * f0 + temp_1
    gradient[2::4] = 5 * f1 - 2 * temp_1
    gradient[3::4] = -5 * f1 - temp_2
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Hydcar(BenchmarkFunction):
    """The HYDCAR function from the CUTEst collection.

    Source: Problems 2a and 2b in More (1989). Original definition in CUTEst:

    - `HYDCAR6.SIF <https://bitbucket.org/optrove/sif/src/master/HYDCAR6.SIF>`_
    - `HYDCAR20.SIF <https://bitbucket.org/optrove/sif/src/master/HYDCAR20.SIF>`_

    """

    n: int
    """The number of plates."""

    m: int
    """The number of components."""

    k: int
    """The index of the feed plate."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _hydcar(x, n=self.n, m=self.m, k=self.k)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_hydcar_jac, n=self.n, m=self.m, k=self.k)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_hydcar_gradient, n=self.n, m=self.m, k=self.k)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params == self.n * (self.m + 2) - 1


@njit
def _hydcar(x_in: NDArray[np.float64], n: int, m: int, k: int) -> NDArray[np.float64]:
    x = x_in[: (n * m)].reshape((n, m))
    t = x_in[(n * m) : 4 * n]
    v = x_in[4 * n :]

    avec = np.array([9.647, 9.953, 9.466], dtype=np.float64)
    bvec = np.array([-2998, -3448.10, -3347.25], dtype=np.float64)
    cvec = np.array([230.66, 235.88, 215.31], dtype=np.float64)
    alp = np.array([37.6, 48.2, 45.4], dtype=np.float64)
    be = np.array([8425, 9395, 10466], dtype=np.float64)
    bep = np.array([24.2, 35.6, 31.9], dtype=np.float64)
    fl = np.array([30, 30, 40], dtype=np.float64)
    tf = 100.0
    b = 40.0
    d = 60.0
    q = 2500000.0

    out = np.empty(n * 5 - 1, dtype=np.float64)
    fvec1 = np.zeros(m, dtype=np.float64)
    fvec3 = np.zeros(m, dtype=np.float64)
    fvec2 = np.zeros((n - 2, m), dtype=np.float64)
    fvec7 = np.zeros(n, dtype=np.float64)
    fvec8 = 0
    fvec9 = np.zeros(n - 2, dtype=np.float64)

    for j in range(m):
        fvec1[j] += x[0, j] * b
        fvec3[j] += -x[n - 1, j]

    for j in range(m):
        fvec1[j] += -1 * x[1, j] * (v[0] + b)
        fvec1[j] += v[0] * x[0, j] * np.exp(avec[j] + (bvec[j] / (t[0] + cvec[j])))
        fvec3[j] += x[n - 2, j] * np.exp(avec[j] + (bvec[j] / (t[n - 2] + cvec[j])))

        fvec8 += (
            (
                v[0]
                * x[0, j]
                * np.exp(avec[j] + (bvec[j] / (t[0] + cvec[j])))
                * (be[j] + bep[j] * t[0])
            )
            + b * x[0, j] * (alp[j] * t[0])
            - x[1, j] * (b + v[0]) * (alp[j] * t[1])
        )

        for i in range(1, n - 1):
            fvec2[i - 1, j] += (
                v[i - 1]
                * x[i - 1, j]
                * (-1)
                * np.exp(avec[j] + (bvec[j] / (t[i - 1] + cvec[j])))
            )
            fvec2[i - 1, j] += (
                v[i] * x[i, j] * np.exp(avec[j] + (bvec[j] / (t[i] + cvec[j])))
            )

            fvec9[i - 1] += (
                v[i]
                * x[i, j]
                * np.exp(avec[j] + (bvec[j] / (t[i] + cvec[j])))
                * (be[j] + bep[j] * t[i])
            )
            fvec9[i - 1] += (
                v[i - 1]
                * x[i - 1, j]
                * (-1)
                * np.exp(avec[j] + (bvec[j] / (t[i - 1] + cvec[j])))
                * (be[j] + bep[j] * t[i - 1])
            )

        for i in range(n):
            fvec7[i] += x[i, j] * np.exp(avec[j] + (bvec[j] / (t[i] + cvec[j])))

    for j in range(m):
        for i in range(1, k):
            fvec2[i - 1, j] += -1 * x[i + 1, j] * (v[i] + b)
            fvec2[i - 1, j] += x[i, j] * (v[i - 1] + b)

        fvec2[k - 1, j] += -1 * x[k + 1, j] * (v[k] - d)
        fvec2[k - 1, j] += x[k, j] * (v[k - 1] + b)

        for i in range(k + 1, n - 1):
            fvec2[i - 1, j] += -1 * x[i + 1, j] * (v[i] - d)
            fvec2[i - 1, j] += x[i, j] * (v[i - 1] - d)

    for j in range(m):
        for i in range(1, k):
            fvec9[i - 1] += 1 * x[i, j] * (v[i - 1] + b) * (alp[j] * t[i])
            fvec9[i - 1] += (-1) * x[i + 1, j] * (v[i] + b) * (alp[j] * t[i + 1])

        fvec9[k - 1] += 1 * x[k, j] * (v[k - 1] + b) * (alp[j] * t[k])
        fvec9[k - 1] += (-1) * x[k + 1, j] * (v[k] - d) * (alp[j] * t[k + 1])

        for i in range(k + 1, n - 1):
            fvec9[i - 1] += 1 * x[i, j] * (v[i - 1] - d) * (alp[j] * t[i])
            fvec9[i - 1] += (-1) * x[i + 1, j] * (v[i] - d) * (alp[j] * t[i + 1])

    smallhf = 0
    for j in range(m):
        fvec2[k - 1, j] -= fl[j]
        smallhf += (tf * alp[j]) * fl[j]
    fvec7 -= 1
    fvec8 -= q
    fvec9[k - 1] -= smallhf

    out[:m] = fvec1 * 1e-2
    out[m : 2 * m] = fvec3
    out[2 * m : (n - 2) * m + 2 * m] = fvec2.flatten() * 1e-2
    out[(n - 2) * m + 2 * m : (n - 2) * m + 2 * m + n] = fvec7
    out[(n - 2) * m + 2 * m + n] = fvec8 * 1e-5
    out[-(n - 2) :] = fvec9 * 1e-5

    return out


def _hydcar_jac(
    x_in: NDArray[np.float64], n: int, m: int, k: int
) -> NDArray[np.float64]:
    x = x_in[: n * m].reshape(n, m)
    t = x_in[n * m : 4 * n].reshape(-1, 1)
    v = x_in[4 * n :]

    avec = np.array([9.647, 9.953, 9.466])
    bvec = np.array([-2998, -3448.10, -3347.25])
    cvec = np.array([230.66, 235.88, 215.31])
    alp = np.array([37.6, 48.2, 45.4])
    be = np.array([8425, 9395, 10466])
    bep = np.array([24.2, 35.6, 31.9])
    flow_difference = np.where(np.arange(n - 1) < k, 40.0, -60.0)

    x_index = np.arange(n * m).reshape(n, m)
    t_index = np.arange(n * m, 4 * n)
    v_index = np.arange(4 * n, len(x_in))

    volatility = np.exp(avec + bvec / (t + cvec))
    jacs = _calculate_distillation_jacs(
        x=x,
        v=v,
        flow_difference=flow_difference,
        volatility=volatility,
        volatility_deriv=-volatility * bvec / (t + cvec) ** 2,
        vapor_enthalpy=be + bep * t,
        vapor_enthalpy_deriv=np.tile(bep, (n, 1)),
        liquid_enthalpy=alp * t,
        liquid_enthalpy_deriv=np.tile(alp, (n, 1)),
        x_index=x_index,
        t_index=t_index,
        v_index=v_index,
    )

    return np.vstack(
        [
            jacs.mass_first * 1e-2,
            jacs.mass_last,
            jacs.mass_middle.reshape(-1, len(x_in)) * 1e-2,
            jacs.vapor_sums,
            jacs.energy_first * 1e-5,
            jacs.energy_middle * 1e-5,
        ]
    )


def _hydcar_gradient(
    x_in: NDArray[np.float64], n: int, m: int, k: int
) -> NDArray[np.float64]:
    return 2 * _hydcar(x_in, n=n, m=m, k=k) @ _hydcar_jac(x_in, n=n, m=m, k=k)


class _DistillationJacs(NamedTuple):
    """Unscaled jacobians of the residuals of a distillation column."""

    mass_first: NDArray[np.float64]
    """Mass balances of the first plate, shape (n_components, n_params)."""

    mass_middle: NDArray[np.float64]
    """Mass balances of the plates between the first and the last, shape
    (n_plates - 2, n_components, n_params)."""

    mass_last: NDArray[np.float64]
    """Mass balances of the last plate, shape (n_components, n_params)."""

    vapor_sums: NDArray[np.float64]
    """Sums of the vapor shares of each plate, shape (n_plates, n_params)."""

    energy_first: NDArray[np.float64]
    """Energy balance of the first plate, shape (n_params,)."""

    energy_middle: NDArray[np.float64]
    """Energy balances of the plates between the first and the last, shape
    (n_plates - 2, n_params)."""


def _calculate_distillation_jacs(
    *,
    x: NDArray[np.float64],
    v: NDArray[np.float64],
    flow_difference: NDArray[np.float64],
    volatility: NDArray[np.float64],
    volatility_deriv: NDArray[np.float64],
    vapor_enthalpy: NDArray[np.float64],
    vapor_enthalpy_deriv: NDArray[np.float64],
    liquid_enthalpy: NDArray[np.float64],
    liquid_enthalpy_deriv: NDArray[np.float64],
    x_index: NDArray[np.int64],
    t_index: NDArray[np.int64],
    v_index: NDArray[np.int64],
) -> _DistillationJacs:
    """Calculate the jacobians of the residuals of a distillation column.

    The Hydcar and Methane functions have the same structure: Vapor flows from each
    plate to the next one and liquid flows back. The residuals are the balances of the
    mass of each component and of the energy on each plate and the sums of the shares
    of the components in the vapor.

    Args:
        x: Shares of the components in the liquid, shape (n_plates, n_components).
        v: Vapor flow from each plate to the next one, shape (n_plates - 1,).
        flow_difference: Liquid flow from the next plate minus the vapor flow to it,
            shape (n_plates - 1,).
        volatility: Ratio of the shares of each component in the vapor and in the
            liquid, shape (n_plates, n_components).
        volatility_deriv: Derivative of volatility with respect to the temperature of
            the plate.
        vapor_enthalpy: Enthalpy of the vapor, shape (n_plates, n_components).
        vapor_enthalpy_deriv: Derivative of vapor_enthalpy with respect to the
            temperature of the plate.
        liquid_enthalpy: Enthalpy of the liquid, shape (n_plates, n_components).
        liquid_enthalpy_deriv: Derivative of liquid_enthalpy with respect to the
            temperature of the plate.
        x_index: Positions of x in the parameters, shape (n_plates, n_components).
        t_index: Positions of the temperatures in the parameters, shape (n_plates,).
        v_index: Positions of v in the parameters, shape (n_plates - 1,).

    Returns:
        The jacobians of the different types of residuals.

    """
    n_plates, n_components = x.shape
    n_params = x_index.size + t_index.size + v_index.size
    plate = np.arange(n_plates - 1)
    row = plate.reshape(-1, 1)
    component = np.arange(n_components)

    # Mass of each component in the vapor from each plate to the next one
    v = v.reshape(-1, 1)
    vapor = v * x[:-1] * volatility[:-1]
    d_vapor = np.zeros((n_plates - 1, n_components, n_params))
    d_vapor[row, component, x_index[:-1]] = v * volatility[:-1]
    d_vapor[row, component, t_index[:-1].reshape(-1, 1)] = (
        v * x[:-1] * volatility_deriv[:-1]
    )
    d_vapor[row, component, v_index.reshape(-1, 1)] = x[:-1] * volatility[:-1]

    # Mass of each component in the liquid that flows back to each plate
    liquid_flow = v + flow_difference.reshape(-1, 1)
    liquid = liquid_flow * x[1:]
    d_liquid = np.zeros((n_plates - 1, n_components, n_params))
    d_liquid[row, component, x_index[1:]] = liquid_flow
    d_liquid[row, component, v_index.reshape(-1, 1)] = x[1:]

    # Mass and energy that leave the first plate for good
    bottom_flow = flow_difference[0]
    d_bottom = np.zeros((n_components, n_params))
    d_bottom[component, x_index[0]] = bottom_flow
    d_bottom_energy = liquid_enthalpy[0] @ d_bottom
    d_bottom_energy[t_index[0]] = bottom_flow * (x[0] @ liquid_enthalpy_deriv[0])

    # Energy in the vapor and liquid flows
    d_vapor_energy = np.einsum("ij,ijk->ik", vapor_enthalpy[:-1], d_vapor)
    d_vapor_energy[plate, t_index[:-1]] += (vapor * vapor_enthalpy_deriv[:-1]).sum(
        axis=1
    )
    d_liquid_energy = np.einsum("ij,ijk->ik", liquid_enthalpy[1:], d_liquid)
    d_liquid_energy[plate, t_index[1:]] += (liquid * liquid_enthalpy_deriv[1:]).sum(
        axis=1
    )

    d_mass_last = np.zeros((n_components, n_params))
    d_mass_last[component, x_index[-1]] = -1
    d_mass_last[component, x_index[-2]] = volatility[-2]
    d_mass_last[component, t_index[-2]] = x[-2] * volatility_deriv[-2]

    all_plates = np.arange(n_plates)
    d_vapor_sums = np.zeros((n_plates, n_params))
    d_vapor_sums[all_plates.reshape(-1, 1), x_index] = volatility
    d_vapor_sums[all_plates, t_index] = (x * volatility_deriv).sum(axis=1)

    return _DistillationJacs(
        mass_first=d_vapor[0] - d_liquid[0] + d_bottom,
        mass_middle=np.diff(d_vapor, axis=0) - np.diff(d_liquid, axis=0),
        mass_last=d_mass_last,
        vapor_sums=d_vapor_sums,
        energy_first=d_vapor_energy[0] - d_liquid_energy[0] + d_bottom_energy,
        energy_middle=np.diff(d_vapor_energy, axis=0)
        - np.diff(d_liquid_energy, axis=0),
    )


@mark.least_squares
@dataclass(frozen=True)
class Methane(BenchmarkFunction):
    """Function of the METHANB8 and METHANL8 problems from the CUTEst collection.

    Source: Problems 2c and 2d in More (1989). Original definition in CUTEst:

    - `METHANL8.SIF <https://bitbucket.org/optrove/sif/src/master/METHANL8.SIF>`_
    - `METHANB8.SIF <https://bitbucket.org/optrove/sif/src/master/METHANB8.SIF>`_

    """

    differentiable = True
    convex = False
    min_n_params = 31
    max_n_params = 31

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _methane(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _methane_jac
        if solver_type == AggregationLevel.SCALAR:
            return _methane_gradient
        return None


def _methane(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = np.zeros(31, dtype=np.float64)
    fvec[0] = 0.01 * (
        0.000826446280991736
        * x[24]
        * x[1]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[0]))
        - x[4] * (693.37 + x[24])
        + 693.37 * x[1]
    )
    fvec[1] = (
        0.000869565217391304 * np.exp(18.5751 - 3632.649 / (239.2 + x[18])) * x[19]
        - x[22]
    )
    fvec[2] = 0.01 * (
        -0.000826446280991736
        * x[24]
        * x[1]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[0]))
        - x[7] * (693.37 + x[25])
        + x[4] * (693.37 + x[24])
        + 0.000833333333333333
        * x[25]
        * x[4]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[3]))
    )
    fvec[3] = -4.5125 + 0.01 * (
        -0.000833333333333333
        * x[25]
        * x[4]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[3]))
        - x[10] * (-442.13 + x[26])
        + x[7] * (693.37 + x[25])
        + 0.000840336134453782
        * x[26]
        * x[7]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[6]))
    )
    fvec[4] = 0.01 * (
        -0.000840336134453782
        * x[26]
        * x[7]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[6]))
        - x[13] * (-442.13 + x[27])
        + x[10] * (-442.13 + x[26])
        + 0.000847457627118644
        * x[27]
        * x[10]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[9]))
    )
    fvec[5] = 0.01 * (
        -0.000847457627118644
        * x[27]
        * x[10]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[9]))
        - x[16] * (-442.13 + x[28])
        + x[13] * (-442.13 + x[27])
        + 0.000854700854700855
        * x[28]
        * x[13]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[12]))
    )
    fvec[6] = 0.01 * (
        -0.000854700854700855
        * x[28]
        * x[13]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[12]))
        - x[19] * (-442.13 + x[29])
        + x[16] * (-442.13 + x[28])
        + 0.000862068965517241
        * x[29]
        * x[16]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[15]))
    )
    fvec[7] = 0.01 * (
        -0.000862068965517241
        * x[29]
        * x[16]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[15]))
        - x[22] * (-442.13 + x[30])
        + x[19] * (-442.13 + x[29])
        + 0.000869565217391304
        * x[30]
        * x[19]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[18]))
    )
    fvec[8] = 0.01 * (
        0.000826446280991736 * x[24] * x[2] * np.exp(18.3443 - 3841.2203 / (228 + x[0]))
        - x[5] * (693.37 + x[24])
        + 693.37 * x[2]
    )
    fvec[9] = (
        0.000869565217391304 * np.exp(18.3443 - 3841.2203 / (228 + x[18])) * x[20]
        - x[23]
    )
    fvec[10] = 0.01 * (
        -0.000826446280991736
        * x[24]
        * x[2]
        * np.exp(18.3443 - 3841.2203 / (228 + x[0]))
        - x[8] * (693.37 + x[25])
        + x[5] * (693.37 + x[24])
        + 0.000833333333333333
        * x[25]
        * x[5]
        * np.exp(18.3443 - 3841.2203 / (228 + x[3]))
    )
    fvec[11] = -6.8425 + 0.01 * (
        -0.000833333333333333
        * x[25]
        * x[5]
        * np.exp(18.3443 - 3841.2203 / (228 + x[3]))
        - x[11] * (-442.13 + x[26])
        + x[8] * (693.37 + x[25])
        + 0.000840336134453782
        * x[26]
        * x[8]
        * np.exp(18.3443 - 3841.2203 / (228 + x[6]))
    )
    fvec[12] = 0.01 * (
        -0.000840336134453782
        * x[26]
        * x[8]
        * np.exp(18.3443 - 3841.2203 / (228 + x[6]))
        - x[14] * (-442.13 + x[27])
        + x[11] * (-442.13 + x[26])
        + 0.000847457627118644
        * x[27]
        * x[11]
        * np.exp(18.3443 - 3841.2203 / (228 + x[9]))
    )
    fvec[13] = 0.01 * (
        -0.000847457627118644
        * x[27]
        * x[11]
        * np.exp(18.3443 - 3841.2203 / (228 + x[9]))
        - x[17] * (-442.13 + x[28])
        + x[14] * (-442.13 + x[27])
        + 0.000854700854700855
        * x[28]
        * x[14]
        * np.exp(18.3443 - 3841.2203 / (228 + x[12]))
    )
    fvec[14] = 0.01 * (
        -0.000854700854700855
        * x[28]
        * x[14]
        * np.exp(18.3443 - 3841.2203 / (228 + x[12]))
        - x[20] * (-442.13 + x[29])
        + x[17] * (-442.13 + x[28])
        + 0.000862068965517241
        * x[29]
        * x[17]
        * np.exp(18.3443 - 3841.2203 / (228 + x[15]))
    )
    fvec[15] = 0.01 * (
        -0.000862068965517241
        * x[29]
        * x[17]
        * np.exp(18.3443 - 3841.2203 / (228 + x[15]))
        - x[23] * (-442.13 + x[30])
        + x[20] * (-442.13 + x[29])
        + 0.000869565217391304
        * x[30]
        * x[20]
        * np.exp(18.3443 - 3841.2203 / (228 + x[18]))
    )
    fvec[16] = (
        -1
        + 0.000826446280991736 * np.exp(18.5751 - 3632.649 / (239.2 + x[0])) * x[1]
        + 0.000826446280991736 * np.exp(18.3443 - 3841.2203 / (228 + x[0])) * x[2]
    )
    fvec[17] = (
        -1
        + 0.000833333333333333 * np.exp(18.5751 - 3632.649 / (239.2 + x[3])) * x[4]
        + 0.000833333333333333 * np.exp(18.3443 - 3841.2203 / (228 + x[3])) * x[5]
    )
    fvec[18] = (
        -1
        + 0.000840336134453782 * np.exp(18.5751 - 3632.649 / (239.2 + x[6])) * x[7]
        + 0.000840336134453782 * np.exp(18.3443 - 3841.2203 / (228 + x[6])) * x[8]
    )
    fvec[19] = (
        -1
        + 0.000847457627118644 * np.exp(18.5751 - 3632.649 / (239.2 + x[9])) * x[10]
        + 0.000847457627118644 * np.exp(18.3443 - 3841.2203 / (228 + x[9])) * x[11]
    )
    fvec[20] = (
        -1
        + 0.000854700854700855 * np.exp(18.5751 - 3632.649 / (239.2 + x[12])) * x[13]
        + 0.000854700854700855 * np.exp(18.3443 - 3841.2203 / (228 + x[12])) * x[14]
    )
    fvec[21] = (
        -1
        + 0.000862068965517241 * np.exp(18.5751 - 3632.649 / (239.2 + x[15])) * x[16]
        + 0.000862068965517241 * np.exp(18.3443 - 3841.2203 / (228 + x[15])) * x[17]
    )
    fvec[22] = (
        -1
        + 0.000869565217391304 * np.exp(18.5751 - 3632.649 / (239.2 + x[18])) * x[19]
        + 0.000869565217391304 * np.exp(18.3443 - 3841.2203 / (228 + x[18])) * x[20]
    )
    fvec[23] = (
        -1
        + 0.00087719298245614 * np.exp(18.5751 - 3632.649 / (239.2 + x[21])) * x[22]
        + 0.00087719298245614 * np.exp(18.3443 - 3841.2203 / (228 + x[21])) * x[23]
    )
    fvec[24] = -83.862 + 1e-5 * (
        0.000826446280991736
        * x[24]
        * x[1]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[0]))
        * (9566.67 + 0.0422 * x[0] * x[0] - 1.59 * x[0])
        + 693.37 * (0.0422 * x[0] * x[0] + 15.97 * x[0]) * x[1]
        - x[4] * (693.37 + x[24]) * (0.0422 * x[3] * x[3] + 15.97 * x[3])
        + 0.000826446280991736
        * x[24]
        * x[2]
        * np.exp(18.3443 - 3841.2203 / (228 + x[0]))
        * (10834.67 + 8.74 * x[0])
        + 12549.997 * x[2] * x[0]
        - 18.1 * x[5] * (693.37 + x[24]) * x[3]
    )
    fvec[25] = 1e-5 * (
        0.000833333333333333
        * x[25]
        * x[4]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[3]))
        * (9566.67 + 0.0422 * x[3] * x[3] - 1.59 * x[3])
        + x[4] * (693.37 + x[24]) * (0.0422 * x[3] * x[3] + 15.97 * x[3])
        - 0.000826446280991736
        * x[24]
        * x[1]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[0]))
        * (9566.67 + 0.0422 * x[0] * x[0] - 1.59 * x[0])
        - x[7] * (693.37 + x[25]) * (0.0422 * x[6] * x[6] + 15.97 * x[6])
        + 0.000833333333333333
        * x[25]
        * x[5]
        * np.exp(18.3443 - 3841.2203 / (228 + x[3]))
        * (10834.67 + 8.74 * x[3])
        + 18.1 * x[5] * (693.37 + x[24]) * x[3]
        - 0.000826446280991736
        * x[24]
        * x[2]
        * np.exp(18.3443 - 3841.2203 / (228 + x[0]))
        * (10834.67 + 8.74 * x[0])
        - 18.1 * x[8] * (693.37 + x[25]) * x[6]
    )
    fvec[26] = -18.9447111025 + 1e-5 * (
        0.000840336134453782
        * x[26]
        * x[7]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[6]))
        * (9566.67 + 0.0422 * x[6] * x[6] - 1.59 * x[6])
        + x[7] * (693.37 + x[25]) * (0.0422 * x[6] * x[6] + 15.97 * x[6])
        - 0.000833333333333333
        * x[25]
        * x[4]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[3]))
        * (9566.67 + 0.0422 * x[3] * x[3] - 1.59 * x[3])
        - x[10] * (-442.13 + x[26]) * (0.0422 * x[9] * x[9] + 15.97 * x[9])
        + 0.000840336134453782
        * x[26]
        * x[8]
        * np.exp(18.3443 - 3841.2203 / (228 + x[6]))
        * (10834.67 + 8.74 * x[6])
        + 18.1 * x[8] * (693.37 + x[25]) * x[6]
        - 0.000833333333333333
        * x[25]
        * x[5]
        * np.exp(18.3443 - 3841.2203 / (228 + x[3]))
        * (10834.67 + 8.74 * x[3])
        - 18.1 * x[11] * (-442.13 + x[26]) * x[9]
    )
    fvec[27] = 1e-5 * (
        0.000847457627118644
        * x[27]
        * x[10]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[9]))
        * (9566.67 + 0.0422 * x[9] * x[9] - 1.59 * x[9])
        + x[10] * (-442.13 + x[26]) * (0.0422 * x[9] * x[9] + 15.97 * x[9])
        - 0.000840336134453782
        * x[26]
        * x[7]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[6]))
        * (9566.67 + 0.0422 * x[6] * x[6] - 1.59 * x[6])
        - x[13] * (-442.13 + x[27]) * (0.0422 * x[12] * x[12] + 15.97 * x[12])
        + 0.000847457627118644
        * x[27]
        * x[11]
        * np.exp(18.3443 - 3841.2203 / (228 + x[9]))
        * (10834.67 + 8.74 * x[9])
        + 18.1 * x[11] * (-442.13 + x[26]) * x[9]
        - 0.000840336134453782
        * x[26]
        * x[8]
        * np.exp(18.3443 - 3841.2203 / (228 + x[6]))
        * (10834.67 + 8.74 * x[6])
        - 18.1 * x[14] * (-442.13 + x[27]) * x[12]
    )
    fvec[28] = 1e-5 * (
        0.000854700854700855
        * x[28]
        * x[13]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[12]))
        * (9566.67 + 0.0422 * x[12] * x[12] - 1.59 * x[12])
        + x[13] * (-442.13 + x[27]) * (0.0422 * x[12] * x[12] + 15.97 * x[12])
        - 0.000847457627118644
        * x[27]
        * x[10]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[9]))
        * (9566.67 + 0.0422 * x[9] * x[9] - 1.59 * x[9])
        - x[16] * (-442.13 + x[28]) * (0.0422 * x[15] * x[15] + 15.97 * x[15])
        + 0.000854700854700855
        * x[28]
        * x[14]
        * np.exp(18.3443 - 3841.2203 / (228 + x[12]))
        * (10834.67 + 8.74 * x[12])
        + 18.1 * x[14] * (-442.13 + x[27]) * x[12]
        - 0.000847457627118644
        * x[27]
        * x[11]
        * np.exp(18.3443 - 3841.2203 / (228 + x[9]))
        * (10834.67 + 8.74 * x[9])
        - 18.1 * x[17] * (-442.13 + x[28]) * x[15]
    )
    fvec[29] = 1e-5 * (
        0.000862068965517241
        * x[29]
        * x[16]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[15]))
        * (9566.67 + 0.0422 * x[15] * x[15] - 1.59 * x[15])
        + x[16] * (-442.13 + x[28]) * (0.0422 * x[15] * x[15] + 15.97 * x[15])
        - 0.000854700854700855
        * x[28]
        * x[13]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[12]))
        * (9566.67 + 0.0422 * x[12] * x[12] - 1.59 * x[12])
        - x[19] * (-442.13 + x[29]) * (0.0422 * x[18] * x[18] + 15.97 * x[18])
        + 0.000862068965517241
        * x[29]
        * x[17]
        * np.exp(18.3443 - 3841.2203 / (228 + x[15]))
        * (10834.67 + 8.74 * x[15])
        + 18.1 * x[17] * (-442.13 + x[28]) * x[15]
        - 0.000854700854700855
        * x[28]
        * x[14]
        * np.exp(18.3443 - 3841.2203 / (228 + x[12]))
        * (10834.67 + 8.74 * x[12])
        - 18.1 * x[20] * (-442.13 + x[29]) * x[18]
    )
    fvec[30] = 1e-5 * (
        0.000869565217391304
        * x[30]
        * x[19]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[18]))
        * (9566.67 + 0.0422 * x[18] * x[18] - 1.59 * x[18])
        + x[19] * (-442.13 + x[29]) * (0.0422 * x[18] * x[18] + 15.97 * x[18])
        - 0.000862068965517241
        * x[29]
        * x[16]
        * np.exp(18.5751 - 3632.649 / (239.2 + x[15]))
        * (9566.67 + 0.0422 * x[15] * x[15] - 1.59 * x[15])
        - x[22] * (-442.13 + x[30]) * (0.0422 * x[21] * x[21] + 15.97 * x[21])
        + 0.000869565217391304
        * x[30]
        * x[20]
        * np.exp(18.3443 - 3841.2203 / (228 + x[18]))
        * (10834.67 + 8.74 * x[18])
        + 18.1 * x[20] * (-442.13 + x[29]) * x[18]
        - 0.000862068965517241
        * x[29]
        * x[17]
        * np.exp(18.3443 - 3841.2203 / (228 + x[15]))
        * (10834.67 + 8.74 * x[15])
        - 18.1 * x[23] * (-442.13 + x[30]) * x[21]
    )
    return fvec


def _methane_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n_plates = 8
    index = np.arange(3 * n_plates).reshape(n_plates, 3)
    t = x[index[:, 0]].reshape(-1, 1)
    pressure = np.arange(1210, 1130, -10).reshape(-1, 1)
    temp = np.array([3632.649, 3841.2203]) / (t + np.array([239.2, 228]))
    volatility = np.exp(np.array([18.5751, 18.3443]) - temp) / pressure
    ones = np.ones(n_plates)
    t = t.flatten()

    jacs = _calculate_distillation_jacs(
        x=x[index[:, 1:]],
        v=x[24:],
        flow_difference=np.where(np.arange(n_plates - 1) < 2, 693.37, -442.13),
        volatility=volatility,
        volatility_deriv=volatility * temp**2 / np.array([3632.649, 3841.2203]),
        vapor_enthalpy=np.column_stack(
            [9566.67 + 0.0422 * t**2 - 1.59 * t, 10834.67 + 8.74 * t]
        ),
        vapor_enthalpy_deriv=np.column_stack([0.0844 * t - 1.59, 8.74 * ones]),
        liquid_enthalpy=np.column_stack([0.0422 * t**2 + 15.97 * t, 18.1 * t]),
        liquid_enthalpy_deriv=np.column_stack([0.0844 * t + 15.97, 18.1 * ones]),
        x_index=index[:, 1:],
        t_index=index[:, 0],
        v_index=np.arange(24, 31),
    )

    rows = []
    for component in range(2):
        rows += [
            jacs.mass_first[component] * 0.01,
            jacs.mass_last[component],
            jacs.mass_middle[:, component] * 0.01,
        ]
    rows += [jacs.vapor_sums, jacs.energy_first * 1e-5, jacs.energy_middle * 1e-5]
    return np.vstack(rows)


def _methane_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 2 * _methane(x) @ _methane_jac(x)


@mark.least_squares
@dataclass(frozen=True)
class Argtrig(BenchmarkFunction):
    """The ARGTRIG function from the CUTEst collection.

    Source: Problem 26 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `ARGTRIG.SIF <https://bitbucket.org/optrove/sif/src/master/ARGTRIG.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 3970.8; the global minimum
    # is zero.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _argtrig(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _argtrig_jac
        if solver_type == AggregationLevel.SCALAR:
            return _argtrig_gradient
        return None


def _argtrig(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = (
        dim_in
        - np.sum(np.cos(x))
        + np.arange(1, dim_in + 1) * (1 - np.cos(x) - np.sin(x))
    )
    return fvec


def _argtrig_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    i = np.arange(1, len(x) + 1)
    return np.sin(x) + np.diag(i * (np.sin(x) - np.cos(x)))


def _argtrig_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    i = np.arange(1, len(x) + 1)
    fvec = _argtrig(x)
    return 2 * (np.sin(x) * fvec.sum() + i * (np.sin(x) - np.cos(x)) * fvec)


@mark.least_squares
@dataclass(frozen=True)
class Artif(BenchmarkFunction):
    """The ARTIF function from the CUTEst collection.

    Source: Irani, Kamat, Ribbens, Walker and Watson (1991). Original definition in
    CUTEst:

    - `ARTIF.SIF <https://bitbucket.org/optrove/sif/src/master/ARTIF.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 0.081; the global minimum
    # is zero.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _artif(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _artif_jac
        if solver_type == AggregationLevel.SCALAR:
            return _artif_gradient
        return None


def _artif(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    xvec = np.zeros(dim_in + 2, dtype=np.float64)
    xvec[1:-1] = x
    fvec = np.zeros(dim_in, dtype=np.float64)
    for i in range(dim_in):
        fvec[i] = -0.05 * (xvec[i + 1] + xvec[i + 2] + xvec[i]) + np.arctan(
            np.sin(np.mod(i + 1, 100) * xvec[i + 1])
        )
    return fvec


def _artif_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    diagonal = _calculate_artif_jac_diagonal(x)
    return _create_tridiagonal_matrix(-0.05, diagonal, -0.05, dim=len(x))


def _artif_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _artif(x)
    gradient = _calculate_artif_jac_diagonal(x) * fvec
    gradient[1:] -= 0.05 * fvec[:-1]
    gradient[:-1] -= 0.05 * fvec[1:]
    return 2 * gradient


def _calculate_artif_jac_diagonal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivative of each residual with respect to its own parameter."""
    factor = np.arange(1, len(x) + 1) % 100
    return factor * np.cos(factor * x) / (1 + np.sin(factor * x) ** 2) - 0.05


@mark.least_squares
@dataclass(frozen=True)
class Arwhdne(BenchmarkFunction):
    """The ARWHDNE function from the CUTEst collection.

    Source: Problem 55 in Conn, Gould, Lescrenier and Toint (1988). Original definition
    in CUTEst:

    - `ARWHDNE.SIF <https://bitbucket.org/optrove/sif/src/master/ARWHDNE.SIF>`_

    """

    differentiable = True
    convex = True
    multimodal = False
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _arwhdne(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _arwhdne_jac
        if solver_type == AggregationLevel.SCALAR:
            return _arwhdne_gradient
        return None


def _arwhdne(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(2 * (dim_in - 1))
    fvec[: dim_in - 1] = x[:-1] ** 2 + x[-1] ** 2
    fvec[dim_in - 1 :] = 4 * x[:-1] - 3
    return fvec


def _arwhdne_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = len(x) - 1
    i = np.arange(n)
    jac = np.zeros((2 * n, len(x)))
    jac[i, i] = 2 * x[:-1]
    jac[i, -1] = 2 * x[-1]
    jac[n + i, i] = 4
    return jac


def _arwhdne_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec_1, fvec_2 = _arwhdne(x).reshape(2, len(x) - 1)
    return np.append(4 * x[:-1] * fvec_1 + 8 * fvec_2, 4 * x[-1] * fvec_1.sum())


@mark.least_squares
@dataclass(frozen=True)
class Bdvalues(BenchmarkFunction):
    """The BDVALUES function from the CUTEst collection.

    Source: A variant of problem 28 in More, Garbow and Hillstrom (1981). Original
    definition in CUTEst:

    - `BDVALUES.SIF <https://bitbucket.org/optrove/sif/src/master/BDVALUES.SIF>`_

    """

    differentiable = True
    convex = False
    # The jacobian is invertible at all parameters. Therefore, the gradient can only be
    # zero where all residuals are zero.
    multimodal = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _bdvalues(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _bdvalues_jac
        if solver_type == AggregationLevel.SCALAR:
            return _bdvalues_gradient
        return None


@njit
def _bdvalues(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    h = 1 / (dim_in + 1)
    xvec = np.zeros(dim_in + 2, dtype=np.float64)
    for i in range(dim_in):
        xvec[i + 1] = x[i]
    fvec = np.zeros(dim_in, dtype=np.float64)
    for i in range(2, dim_in + 2):
        fvec[i - 2] = (
            -xvec[i - 2]
            + 2 * xvec[i - 1]
            - xvec[i]
            + 0.5 * h**2 * (xvec[i - 1] + i * h + 1) ** 3
        )
    return fvec


def _bdvalues_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    diagonal = _calculate_bdvalues_jac_diagonal(x)
    return _create_tridiagonal_matrix(-1, diagonal, -1, dim=len(x))


def _bdvalues_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _bdvalues(x)
    gradient = _calculate_bdvalues_jac_diagonal(x) * fvec
    gradient[1:] -= fvec[:-1]
    gradient[:-1] -= fvec[1:]
    return 2 * gradient


def _calculate_bdvalues_jac_diagonal(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calculate the derivative of each residual with respect to its own parameter."""
    h = 1 / (len(x) + 1)
    i = np.arange(2, len(x) + 2)
    return 2 + 1.5 * h**2 * (x + i * h + 1) ** 2


@mark.least_squares
@dataclass(frozen=True)
class Bratu2d(BenchmarkFunction):
    """The BRATU2D function from the CUTEst collection.

    Source: Problem 3 in More (1989). Original definition in CUTEst:

    - `BRATU2D.SIF <https://bitbucket.org/optrove/sif/src/master/BRATU2D.SIF>`_
    - `BRATU2DT.SIF <https://bitbucket.org/optrove/sif/src/master/BRATU2DT.SIF>`_

    """

    alpha: float
    """The parameter of the Bratu equation."""

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 6.28; the global minimum
    # is zero.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _bratu_2d(x, alpha=self.alpha)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_bratu_2d_jac, alpha=self.alpha)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_bratu_2d_gradient, alpha=self.alpha)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return math.isqrt(n_params) ** 2 == n_params


def _bratu_2d(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    x = x.reshape((int(np.sqrt(len(x))), int(np.sqrt(len(x)))))
    p = x.shape[0] + 2
    h = 1 / (p - 1)
    c = h**2 * alpha
    xvec = np.zeros((x.shape[0] + 2, x.shape[1] + 2), dtype=np.float64)
    xvec[1 : x.shape[0] + 1, 1 : x.shape[1] + 1] = x
    fvec = np.zeros(x.shape)
    for i in range(2, p):
        for j in range(2, p):
            fvec[i - 2, j - 2] = (
                4 * xvec[i - 1, j - 1]
                - xvec[i, j - 1]
                - xvec[i - 2, j - 1]
                - xvec[i - 1, j]
                - xvec[i - 1, j - 2]
                - c * np.exp(xvec[i - 1, j - 1])
            )
    return fvec.flatten()


def _bratu_2d_jac(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    n = math.isqrt(len(x))
    c = alpha / (n + 1) ** 2
    return _create_laplace_matrix(n, n_dims=2) - np.diag(c * np.exp(x))


def _bratu_2d_gradient(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    n = math.isqrt(len(x))
    c = alpha / (n + 1) ** 2
    fvec = _bratu_2d(x, alpha=alpha)
    laplace_part = _apply_laplace_matrix(fvec.reshape(n, n)).flatten()
    return 2 * (laplace_part - c * np.exp(x) * fvec)


def _create_laplace_matrix(n: int, n_dims: int) -> NDArray[np.float64]:
    """Create the matrix of a discretized negative Laplace operator.

    Multiplying the matrix with the flattened values on a grid gives, for each grid
    point, the value times ``2 * n_dims`` minus the values of all direct neighbors.

    Args:
        n: The number of grid points in each dimension.
        n_dims: The number of dimensions of the grid.

    Returns:
        The matrix, shape (n**n_dims, n**n_dims).

    """
    matrix = _create_tridiagonal_matrix(-1, 2, -1, dim=n)
    out = matrix
    for _ in range(n_dims - 1):
        out = np.kron(out, np.eye(n)) + np.kron(np.eye(len(out)), matrix)
    return out


def _apply_laplace_matrix(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Multiply the matrix from _create_laplace_matrix with the values on a grid.

    Args:
        values: The values on the grid, shape (n, ..., n).

    Returns:
        The product, in the same shape as values.

    """
    out = 2 * values.ndim * values
    for axis in range(values.ndim):
        moved_values = np.moveaxis(values, axis, 0)
        # this is a view, i.e. changing it also changes out
        moved_out = np.moveaxis(out, axis, 0)
        moved_out[1:] -= moved_values[:-1]
        moved_out[:-1] -= moved_values[1:]
    return out


@mark.least_squares
@dataclass(frozen=True)
class Bratu3d(BenchmarkFunction):
    """The BRATU3D function from the CUTEst collection.

    Source: Problem 3 in More (1989). Original definition in CUTEst:

    - `BRATU3D.SIF <https://bitbucket.org/optrove/sif/src/master/BRATU3D.SIF>`_

    """

    alpha: float
    """The parameter of the Bratu equation."""

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 0.515; the global minimum
    # is zero.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _bratu_3d(x, alpha=self.alpha)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_bratu_3d_jac, alpha=self.alpha)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_bratu_3d_gradient, alpha=self.alpha)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return round(n_params ** (1 / 3)) ** 3 == n_params


def _bratu_3d(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    n = round(np.cbrt(len(x)))
    x = x.reshape((n, n, n))
    p = x.shape[0] + 2
    h = 1 / (p - 1)
    c = h**2 * alpha
    xvec = np.zeros((x.shape[0] + 2, x.shape[1] + 2, x.shape[2] + 2), dtype=np.float64)
    xvec[1 : x.shape[0] + 1, 1 : x.shape[1] + 1, 1 : x.shape[2] + 1] = x
    fvec = np.zeros(x.shape, dtype=np.float64)
    for i in range(2, p):
        for j in range(2, p):
            for k in range(2, p):
                fvec[i - 2, j - 2, k - 2] = (
                    6 * xvec[i - 1, j - 1, k - 1]
                    - xvec[i, j - 1, k - 1]
                    - xvec[i - 2, j - 1, k - 1]
                    - xvec[i - 1, j, k - 1]
                    - xvec[i - 1, j - 2, k - 1]
                    - xvec[i - 1, j - 1, k]
                    - xvec[i - 1, j - 1, k - 2]
                    - c * np.exp(xvec[i - 1, j - 1, k - 1])
                )
    return fvec.flatten()


def _bratu_3d_jac(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    n = round(np.cbrt(len(x)))
    c = alpha / (n + 1) ** 2
    return _create_laplace_matrix(n, n_dims=3) - np.diag(c * np.exp(x))


def _bratu_3d_gradient(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    n = round(np.cbrt(len(x)))
    c = alpha / (n + 1) ** 2
    fvec = _bratu_3d(x, alpha=alpha)
    laplace_part = _apply_laplace_matrix(fvec.reshape(n, n, n)).flatten()
    return 2 * (laplace_part - c * np.exp(x) * fvec)


@mark.least_squares
@dataclass(frozen=True)
class Broydn3d(BenchmarkFunction):
    """The BROYDN3D function from the CUTEst collection.

    Source: Problem 30 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `BROYDN3D.SIF <https://bitbucket.org/optrove/sif/src/master/BROYDN3D.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 1.02; the global minimum
    # is zero.
    multimodal = True
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _broydn_3d(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _broydn_3d_jac
        if solver_type == AggregationLevel.SCALAR:
            return _broydn_3d_gradient
        return None


def _broydn_3d(x: NDArray[np.float64]) -> NDArray[np.float64]:
    kappa_1 = 2
    kappa_2 = 1
    fvec = np.zeros_like(x)
    fvec[0] = -2 * x[1] + kappa_2 + (3 - kappa_1 * x[0]) * x[0]
    fvec[1 : len(x) - 1] = (
        -x[:-2] - 2 * x[2:] + kappa_2 + (3 - kappa_1 * x[1:-1]) * x[1:-1]
    )
    fvec[-1] = -x[-2] + kappa_2 + (3 - kappa_1 * x[-1]) * x[-1]
    return fvec


def _broydn_3d_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return _create_tridiagonal_matrix(-1, 3 - 4 * x, -2, dim=len(x))


def _broydn_3d_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _broydn_3d(x)
    gradient = (3 - 4 * x) * fvec
    gradient[:-1] -= fvec[1:]
    gradient[1:] -= 2 * fvec[:-1]
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class BroydnBd(BenchmarkFunction):
    """The BROYDNBD function from the CUTEst collection.

    Source: Problem 31 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `BROYDNBD.SIF <https://bitbucket.org/optrove/sif/src/master/BROYDNBD.SIF>`_

    Squares and cubes are not interchanged in the middle part, as they are in CUTEst. As
    in CUTEst, the residuals do not contain the constant 1 of the function in the
    cited source. Therefore, all residuals are zero if all parameters are zero.

    """

    differentiable = True
    convex = False
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _broydn_bd(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _broydn_bd_jac
        if solver_type == AggregationLevel.SCALAR:
            return _broydn_bd_gradient
        return None


def _broydn_bd(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(dim_in, dtype=np.float64)
    for i in range(1, 1 + dim_in):
        ji = []
        lb = max(1, i - 5)
        ub = min(dim_in, i + 1)
        for j in range(lb, ub + 1):
            if j != i:
                ji.append(j)
        fvec[i - 1] = x[i - 1] * (2 + 5 * x[i - 1] ** 2) - np.sum(
            x[np.array(ji) - 1] * (1 + x[np.array(ji) - 1])
        )
    return fvec


def _broydn_bd_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.diag(2 + 15 * x**2) - _get_broydn_bd_neighbors(len(x)) * (1 + 2 * x)


def _broydn_bd_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _broydn_bd(x)
    neighbors = _get_broydn_bd_neighbors(len(x))
    return 2 * ((2 + 15 * x**2) * fvec - (1 + 2 * x) * (fvec @ neighbors))


def _get_broydn_bd_neighbors(dim_in: int) -> NDArray[np.float64]:
    """Get a matrix of ones and zeros that shows which residual depends on which params.

    Each residual depends on the five previous and the next parameter. The dependency
    on its own parameter has a different form and is not included.

    """
    return np.tri(dim_in, k=1) - np.tri(dim_in, k=-6) - np.eye(dim_in)


@mark.least_squares
@dataclass(frozen=True)
class Cbratu2d(BenchmarkFunction):
    """The CBRATU2D function from the CUTEst collection.

    Source: Problem 3 in More (1989). Original definition in CUTEst:

    - `CBRATU2D.SIF <https://bitbucket.org/optrove/sif/src/master/CBRATU2D.SIF>`_

    """

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _cbratu_2d(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _cbratu_2d_jac
        if solver_type == AggregationLevel.SCALAR:
            return _cbratu_2d_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params % 2 == 0 and math.isqrt(n_params // 2) ** 2 == n_params // 2


def _cbratu_2d(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = int(np.sqrt(len(x) / 2))
    x = x.reshape((2, n, n))
    xvec = np.zeros((x.shape[0], x.shape[1] + 2, x.shape[2] + 2), dtype=np.float64)
    xvec[0, 1 : x.shape[1] + 1, 1 : x.shape[2] + 1] = x[0, :, :]
    xvec[1, 1 : x.shape[1] + 1, 1 : x.shape[2] + 1] = x[1, :, :]
    p = x.shape[1] + 2
    h = 1 / (p - 1)
    alpha = 5
    c = h**2 * alpha
    fvec = np.zeros(x.shape, dtype=np.float64)
    for i in range(2, p):
        for j in range(2, p):
            fvec[0, i - 2, j - 2] = (
                4 * xvec[0, i - 1, j - 1]
                - xvec[0, i, j - 1]
                - xvec[0, i - 2, j - 1]
                - xvec[0, i - 1, j]
                - xvec[0, i - 1, j - 2]
                - c * np.exp(xvec[0, i - 1, j - 1]) * np.cos(xvec[1, i - 1, j - 1])
            )
            fvec[1, i - 2, j - 2] = (
                4 * xvec[1, i - 1, j - 1]
                - xvec[1, i, j - 1]
                - xvec[1, i - 2, j - 1]
                - xvec[1, i - 1, j]
                - xvec[1, i - 1, j - 2]
                - c * np.exp(xvec[0, i - 1, j - 1]) * np.sin(xvec[1, i - 1, j - 1])
            )
    return fvec.flatten()


def _cbratu_2d_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = math.isqrt(len(x) // 2)
    real, imaginary = _calculate_cbratu_2d_exponential(x)
    diagonal_block = _create_laplace_matrix(n, n_dims=2) - np.diag(real)
    return np.block(
        [
            [diagonal_block, np.diag(imaginary)],
            [-np.diag(imaginary), diagonal_block],
        ]
    )


def _cbratu_2d_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = math.isqrt(len(x) // 2)
    real, imaginary = _calculate_cbratu_2d_exponential(x)
    f1, f2 = _cbratu_2d(x).reshape(2, n**2)
    laplace_1 = _apply_laplace_matrix(f1.reshape(n, n)).flatten()
    laplace_2 = _apply_laplace_matrix(f2.reshape(n, n)).flatten()
    wrt_real = laplace_1 - real * f1 - imaginary * f2
    wrt_imaginary = laplace_2 + imaginary * f1 - real * f2
    return 2 * np.concatenate([wrt_real, wrt_imaginary])


def _calculate_cbratu_2d_exponential(
    x: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate the real and imaginary part of the exponential term at each point."""
    alpha = 5
    n = math.isqrt(len(x) // 2)
    x1, x2 = x.reshape(2, n**2)
    c = alpha / (n + 1) ** 2
    return c * np.exp(x1) * np.cos(x2), c * np.exp(x1) * np.sin(x2)


@mark.least_squares
@dataclass(frozen=True)
class Chandheq(BenchmarkFunction):
    """The CHANDHEQ function from the CUTEst collection.

    Source: Problem 4 in More (1989). Original definition in CUTEst:

    - `CHANDHEQ.SIF <https://bitbucket.org/optrove/sif/src/master/CHANDHEQ.SIF>`_

    """

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _chandheq(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _chandheq_jac
        if solver_type == AggregationLevel.SCALAR:
            return _chandheq_gradient
        return None


def _chandheq(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return x - 1 - x * (_create_chandheq_kernel(len(x)) @ x)


def _chandheq_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    kernel = _create_chandheq_kernel(len(x))
    return np.diag(1 - kernel @ x) - x.reshape(-1, 1) * kernel


def _chandheq_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    kernel = _create_chandheq_kernel(len(x))
    fvec = _chandheq(x)
    return 2 * ((1 - kernel @ x) * fvec - (x * fvec) @ kernel)


def _create_chandheq_kernel(dim: int) -> NDArray[np.float64]:
    """Create the matrix that approximates the integral in the Chandrasekhar equation.

    The parameters are the values of the unknown function on an equally spaced grid.
    The constant in the original problem, which can be between zero and one, is one.

    """
    grid = np.arange(1, dim + 1) / dim
    return 0.5 / dim * grid.reshape(-1, 1) / (grid.reshape(-1, 1) + grid)


@mark.least_squares
@dataclass(frozen=True)
class Chemrcta(BenchmarkFunction):
    """The CHEMRCTA function from the CUTEst collection.

    Source: Problem 8, equations 8.6 to 8.9, in More (1989). Original definition in
    CUTEst:

    - `CHEMRCTA.SIF <https://bitbucket.org/optrove/sif/src/master/CHEMRCTA.SIF>`_

    The constant ``beta`` has no influence, because its two terms cancel out. This is
    also the case in CUTEst. In other descriptions of tubular reactors, it is
    multiplied by the difference between the temperature and a reference temperature. We
    follow CUTEst because we could not access the source.

    """

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _chemrcta(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _chemrcta_jac
        if solver_type == AggregationLevel.SCALAR:
            return _chemrcta_gradient
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params >= 4 and n_params % 2 == 0


@njit
def _chemrcta(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = int(len(x) / 2)
    x = x.reshape((2, dim_in))
    fvec = np.zeros(2 * dim_in, dtype=np.float64)

    # define some auxiliary params
    pem = 1.0
    peh = 5.0
    d = 0.135
    b = 0.5
    beta = 2.0
    gamma = 25.0
    h = 1 / (dim_in - 1)
    cu1 = -h * pem
    cui1 = 1 / (h**2 * pem) + 1 / h
    cui = -1 / h - 2 / (h**2 * pem)
    ct1 = -h * peh
    cti1 = 1 / (h**2 * peh) + 1 / h
    cti = -beta - 1 / h - 2 / (h**2 * peh)

    fvec[0] = cu1 * x[0, 1] - x[0, 0] + h * pem
    fvec[1] = ct1 * x[1, 1] - x[1, 0] + h * peh
    for i in range(2, dim_in):
        fvec[i] = (
            -d * x[0, i - 1] * np.exp(gamma - gamma / x[1, i - 1])
            + (cui1) * x[0, i - 2]
            + cui * x[0, i - 1]
            + x[0, i] / (h**2 * pem)
        )
        fvec[dim_in - 2 + i] = (
            b * d * x[0, i - 1] * np.exp(gamma - gamma / x[1, i - 1])
            + beta * x[1, i - 1]
            + cti1 * x[1, i - 2]
            + cti * x[1, i - 1]
            + x[1, i] / (h**2 * peh)
        )
    fvec[-2] = x[0, -1] - x[0, -2]
    fvec[-1] = x[1, -1] - x[1, -2]
    return fvec


def _chemrcta_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = len(x) // 2
    pem = 1.0
    peh = 5.0
    d = 0.135
    b = 0.5
    gamma = 25.0
    h = 1 / (n - 1)

    # positions of the two variables at the inner grid points in the parameters
    i = np.arange(1, n - 1)
    k = n + i
    exp_term = d * np.exp(gamma - gamma / x[k])
    exp_term_deriv = x[i] * exp_term * gamma / x[k] ** 2

    jac = np.zeros((2 * n, 2 * n))
    jac[0, 0] = -1
    jac[0, 1] = -h * pem
    jac[1, n] = -1
    jac[1, n + 1] = -h * peh

    jac[i + 1, i - 1] = 1 / (h**2 * pem) + 1 / h
    jac[i + 1, i] = -1 / h - 2 / (h**2 * pem) - exp_term
    jac[i + 1, i + 1] = 1 / (h**2 * pem)
    jac[i + 1, k] = -exp_term_deriv

    jac[k - 1, k - 1] = 1 / (h**2 * peh) + 1 / h
    jac[k - 1, k] = -1 / h - 2 / (h**2 * peh) + b * exp_term_deriv
    jac[k - 1, k + 1] = 1 / (h**2 * peh)
    jac[k - 1, i] = b * exp_term

    jac[-2, n - 2] = -1
    jac[-2, n - 1] = 1
    jac[-1, -2] = -1
    jac[-1, -1] = 1
    return jac


def _chemrcta_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 2 * _chemrcta(x) @ _chemrcta_jac(x)


@mark.least_squares
@dataclass(frozen=True)
class Chemrctb(BenchmarkFunction):
    """The CHEMRCTB function from the CUTEst collection.

    Source: Problem 8, equations 8.10 and 8.11, in More (1989). Original definition in
    CUTEst:

    - `CHEMRCTB.SIF <https://bitbucket.org/optrove/sif/src/master/CHEMRCTB.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 0.0014; the global minimum
    # is zero.
    multimodal = True
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _chemrctb(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _chemrctb_jac
        if solver_type == AggregationLevel.SCALAR:
            return _chemrctb_gradient
        return None


@njit
def _chemrctb(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = int(len(x))
    fvec = np.zeros(dim_in, dtype=np.float64)

    # define some auxiliary params
    pe = 5.0
    d = 0.135
    b = 0.5
    gamma = 25.0
    h = 1 / (dim_in - 1)
    ct1 = -h * pe
    cti1 = 1 / (h**2 * pe) + 1 / h
    cti = -1 / h - 2 / (h**2 * pe)

    fvec[0] = ct1 * x[1] - x[0] + h * pe
    for i in range(2, dim_in):
        fvec[i - 1] = (
            d * (b + 1 - x[i - 1]) * np.exp(gamma - gamma / x[i - 1])
            + cti1 * x[i - 2]
            + cti * x[i - 1]
            + x[i] / (h**2 * pe)
        )
    fvec[-1] = x[-1] - x[-2]
    return fvec


def _chemrctb_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    pe = 5.0
    d = 0.135
    b = 0.5
    gamma = 25.0
    h = 1 / (dim_in - 1)

    inner = x[1:-1]
    exp_term = d * np.exp(gamma - gamma / inner)
    exp_term_deriv = exp_term * ((b + 1 - inner) * gamma / inner**2 - 1)

    lower = np.full(dim_in - 1, 1 / (h**2 * pe) + 1 / h)
    lower[-1] = -1
    diagonal = np.ones(dim_in)
    diagonal[0] = -1
    diagonal[1:-1] = -1 / h - 2 / (h**2 * pe) + exp_term_deriv
    upper = np.full(dim_in - 1, 1 / (h**2 * pe))
    upper[0] = -h * pe
    return _create_tridiagonal_matrix(lower, diagonal, upper, dim=dim_in)


def _chemrctb_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return 2 * _chemrctb(x) @ _chemrctb_jac(x)


@mark.least_squares
@dataclass(frozen=True)
class Chnrsbne(BenchmarkFunction):
    """The CHNRSBNE function from the CUTEst collection.

    Source: Toint (1978). Original definition in CUTEst:

    - `CHNRSBNE.SIF <https://bitbucket.org/optrove/sif/src/master/CHNRSBNE.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 3.92; the global minimum
    # is zero.
    multimodal = True
    min_n_params = 50
    max_n_params = 50

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _chnrsbne(x, alfa=chnrsbne_alfa)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_chnrsbne_jac, alfa=chnrsbne_alfa)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_chnrsbne_gradient, alfa=chnrsbne_alfa)
        return None


def _chnrsbne(x: NDArray[np.float64], alfa: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(2 * (dim_in - 1))
    fvec[: dim_in - 1] = 4 * alfa[1:] * (x[:-1] - x[1:] ** 2)
    fvec[dim_in - 1 :] = x[1:] - 1
    return fvec


def _chnrsbne_jac(
    x: NDArray[np.float64], alfa: NDArray[np.float64]
) -> NDArray[np.float64]:
    n = len(x) - 1
    i = np.arange(n)
    jac = np.zeros((2 * n, len(x)))
    jac[i, i] = 4 * alfa[1:]
    jac[i, i + 1] = -8 * alfa[1:] * x[1:]
    jac[n + i, i + 1] = 1
    return jac


def _chnrsbne_gradient(
    x: NDArray[np.float64], alfa: NDArray[np.float64]
) -> NDArray[np.float64]:
    fvec_1, fvec_2 = _chnrsbne(x, alfa=alfa).reshape(2, len(x) - 1)
    gradient = np.zeros(len(x))
    gradient[:-1] = 8 * alfa[1:] * fvec_1
    gradient[1:] += -16 * alfa[1:] * x[1:] * fvec_1 + 2 * fvec_2
    return gradient


@mark.least_squares
@dataclass(frozen=True)
class Drcavty(BenchmarkFunction):
    """The DRCAVTY function from the CUTEst collection.

    Source: Brown and Saad (1990), with the boundary conditions of Kaporin and Axelsson
    (1995). Original definition in CUTEst:

    - `DRCAVTY1.SIF <https://bitbucket.org/optrove/sif/src/master/DRCAVTY1.SIF>`_
    - `DRCAVTY2.SIF <https://bitbucket.org/optrove/sif/src/master/DRCAVTY2.SIF>`_
    - `DRCAVTY3.SIF <https://bitbucket.org/optrove/sif/src/master/DRCAVTY3.SIF>`_

    """

    r: float
    """The Reynolds number."""

    differentiable = True
    convex = False
    # With a Reynolds number of 1000, there is a local minimum with a function value of
    # about 0.00545; the global minimum is zero.
    multimodal = True

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _drcavty(x, r=self.r)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_drcavty_jac, r=self.r)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_drcavty_gradient, r=self.r)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return math.isqrt(n_params) ** 2 == n_params


@njit
def _drcavty(x: NDArray[np.float64], r: float) -> NDArray[np.float64]:
    m = int(np.sqrt(len(x)))
    x = x.reshape((m, m))
    h = 1 / (m + 2)
    xvec = np.zeros((m + 4, m + 4), dtype=np.float64)
    xvec[2 : m + 2, 2 : m + 2] = x
    xvec[-2, :] = -h / 2
    xvec[-1, :] = h / 2
    fvec = np.zeros(x.shape, dtype=np.float64)
    for i in range(m):
        for j in range(m):
            fvec[i, j] = (
                20 * xvec[i + 2, j + 2]
                - 8 * xvec[i + 1, j + 2]
                - 8 * xvec[i + 3, j + 2]
                - 8 * xvec[i + 2, j + 1]
                - 8 * xvec[i + 2, j + 3]
                + 2 * xvec[i + 1, j + 3]
                + 2 * xvec[i + 3, j + 1]
                + 2 * xvec[i + 1, j + 1]
                + 2 * xvec[i + 3, j + 3]
                + xvec[i, j + 2]
                + xvec[i + 4, j + 2]
                + xvec[i + 2, j]
                + xvec[i + 2, j + 4]
                + (r / 4)
                * (xvec[i + 2, j + 3] - xvec[i + 2, j + 1])
                * (
                    xvec[i, j + 2]
                    + xvec[i + 1, j + 1]
                    + xvec[i + 1, j + 3]
                    - 4 * xvec[i + 1, j + 2]
                    + 4 * xvec[i + 3, j + 2]
                    - xvec[i + 3, j + 1]
                    - xvec[i + 3, j + 3]
                    - xvec[i + 4, j + 2]
                )
                - (r / 4)
                * (xvec[i + 3, j + 2] - xvec[i + 1, j + 2])
                * (
                    xvec[i + 2, j]
                    + xvec[i + 1, j + 1]
                    + xvec[i + 3, j + 1]
                    - 4 * xvec[i + 2, j + 1]
                    + 4 * xvec[i + 2, j + 3]
                    - xvec[i + 1, j + 3]
                    - xvec[i + 3, j + 3]
                    - xvec[i + 2, j + 4]
                )
            )

    return fvec.flatten()


def _drcavty_jac(x: NDArray[np.float64], r: float) -> NDArray[np.float64]:
    m = math.isqrt(len(x))
    h = 1 / (m + 2)
    values = np.zeros((m + 4, m + 4))
    values[2:-2, 2:-2] = x.reshape(m, m)
    values[-2, :] = -h / 2
    values[-1, :] = h / 2

    # ``index`` contains the position of each grid point in x. The derivatives with
    # respect to the fixed points at the boundary are collected in an additional last
    # column that is dropped in the end.
    index = np.full((m + 4, m + 4), m**2)
    index[2:-2, 2:-2] = np.arange(m**2).reshape(m, m)
    i, j = (arr.flatten() + 2 for arr in np.indices((m, m)))

    # Each residual is linear + r / 4 * (a * b - c * d). All five terms are weighted
    # sums of grid points. The keys are the positions relative to the residual.
    linear = {
        (0, 0): 20,
        (-1, 0): -8,
        (1, 0): -8,
        (0, -1): -8,
        (0, 1): -8,
        (-1, -1): 2,
        (-1, 1): 2,
        (1, -1): 2,
        (1, 1): 2,
        (-2, 0): 1,
        (2, 0): 1,
        (0, -2): 1,
        (0, 2): 1,
    }
    a = {(0, 1): 1, (0, -1): -1}
    b = {
        (-2, 0): 1,
        (-1, -1): 1,
        (-1, 1): 1,
        (-1, 0): -4,
        (1, 0): 4,
        (1, -1): -1,
        (1, 1): -1,
        (2, 0): -1,
    }
    c = {(1, 0): 1, (-1, 0): -1}
    d = {
        (0, -2): 1,
        (-1, -1): 1,
        (1, -1): 1,
        (0, -1): -4,
        (0, 1): 4,
        (-1, 1): -1,
        (1, 1): -1,
        (0, 2): -1,
    }

    def _evaluate(weights: dict[tuple[int, int], int]) -> NDArray[np.float64]:
        terms = [w * values[i + di, j + dj] for (di, dj), w in weights.items()]
        return np.sum(terms, axis=0)

    jac = np.zeros((m**2, m**2 + 1))
    rows = np.arange(m**2)
    for factor, weights in [
        (1.0, linear),
        (r / 4 * _evaluate(b), a),
        (r / 4 * _evaluate(a), b),
        (-r / 4 * _evaluate(d), c),
        (-r / 4 * _evaluate(c), d),
    ]:
        for (di, dj), weight in weights.items():
            jac[rows, index[i + di, j + dj]] += factor * weight
    return jac[:, :-1]


def _drcavty_gradient(x: NDArray[np.float64], r: float) -> NDArray[np.float64]:
    return 2 * _drcavty(x, r=r) @ _drcavty_jac(x, r=r)


@mark.least_squares
@dataclass(frozen=True)
class Freurone(BenchmarkFunction):
    """The FREURONE function from the CUTEst collection.

    Source: Problem 2 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `FREURONE.SIF <https://bitbucket.org/optrove/sif/src/master/FREURONE.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 7563.4 and a better one
    # with 7378.3.
    multimodal = True
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _freurone(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _freurone_jac
        if solver_type == AggregationLevel.SCALAR:
            return _freurone_gradient
        return None


def _freurone(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros((2, dim_in - 1), dtype=np.float64)
    for i in range(dim_in - 1):
        fvec[0, i] = (5.0 - x[i + 1]) * x[i + 1] ** 2 + x[i] - 2 * x[i + 1] - 13.0
        fvec[1, i] = (1.0 + x[i + 1]) * x[i + 1] ** 2 + x[i] - 14 * x[i + 1] - 29.0
    return fvec.flatten()


def _freurone_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    n = len(x) - 1
    i = np.arange(n)
    jac = np.zeros((2 * n, len(x)))
    jac[i, i] = 1
    jac[i, i + 1] = (10 - 3 * x[1:]) * x[1:] - 2
    jac[n + i, i] = 1
    jac[n + i, i + 1] = (2 + 3 * x[1:]) * x[1:] - 14
    return jac


def _freurone_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec_1, fvec_2 = _freurone(x).reshape(2, len(x) - 1)
    gradient = np.zeros(len(x))
    gradient[:-1] = fvec_1 + fvec_2
    gradient[1:] += ((10 - 3 * x[1:]) * x[1:] - 2) * fvec_1
    gradient[1:] += ((2 + 3 * x[1:]) * x[1:] - 14) * fvec_2
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Hatfldg(BenchmarkFunction):
    """The HATFLDG function from the CUTEst collection.

    Source: Page 49 in the OPTIMA user manual (1989). Original definition in CUTEst:

    - `HATFLDG.SIF <https://bitbucket.org/optrove/sif/src/master/HATFLDG.SIF>`_

    """

    differentiable = True
    convex = False
    # There is a local minimum with a function value of about 0.434; the global minimum
    # is zero.
    multimodal = True
    min_n_params = 13

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _hatfldg(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _hatfldg_jac
        if solver_type == AggregationLevel.SCALAR:
            return _hatfldg_gradient
        return None


def _hatfldg(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(dim_in, dtype=np.float64)
    for i in range(1, dim_in - 1):
        fvec[i - 1] = x[i] * (x[i - 1] - x[i + 1]) + x[i] - x[12] + 1
    fvec[-2] = x[0] - x[12] + 1 - x[0] * x[1]
    fvec[-1] = x[-1] - x[12] + 1 + x[-2] * x[-1]
    return fvec


def _hatfldg_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    i = np.arange(1, dim_in - 1)
    jac = np.zeros((dim_in, dim_in))
    jac[i - 1, i - 1] = x[1:-1]
    jac[i - 1, i] = x[:-2] - x[2:] + 1
    jac[i - 1, i + 1] = -x[1:-1]
    jac[-2, 0] = 1 - x[1]
    jac[-2, 1] = -x[0]
    jac[-1, -2] = x[-1]
    jac[-1, -1] = 1 + x[-2]
    # the parameter with index 12 is part of all residuals
    jac[:, 12] -= 1
    return jac


def _hatfldg_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _hatfldg(x)
    gradient = np.zeros(len(x))
    gradient[:-2] += x[1:-1] * fvec[:-2]
    gradient[1:-1] += (x[:-2] - x[2:] + 1) * fvec[:-2]
    gradient[2:] -= x[1:-1] * fvec[:-2]
    gradient[0] += (1 - x[1]) * fvec[-2]
    gradient[1] -= x[0] * fvec[-2]
    gradient[-2] += x[-1] * fvec[-1]
    gradient[-1] += (1 + x[-2]) * fvec[-1]
    gradient[12] -= fvec.sum()
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Integreq(BenchmarkFunction):
    """The INTEGREQ function from the CUTEst collection.

    Source: Problem 29 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `INTEGREQ.SIF <https://bitbucket.org/optrove/sif/src/master/INTEGREQ.SIF>`_

    """

    differentiable = True
    convex = False
    # The jacobian is invertible at all parameters. Therefore, the gradient can only be
    # zero where all residuals are zero.
    multimodal = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _integreq(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _integreq_jac
        if solver_type == AggregationLevel.SCALAR:
            return _integreq_gradient
        return None


def _integreq(x: NDArray[np.float64]) -> NDArray[np.float64]:
    h = 1 / (len(x) + 1)
    t = np.arange(1, len(x) + 1) * h
    return x + h / 2 * _create_integreq_kernel(len(x)) @ (x + t + 1) ** 3


def _integreq_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.eye(len(x)) + _calculate_integreq_integral_derivative(x)


def _integreq_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    fvec = _integreq(x)
    return 2 * (fvec + fvec @ _calculate_integreq_integral_derivative(x))


def _calculate_integreq_integral_derivative(
    x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the derivative of the discretized integral in each residual.

    Args:
        x: The parameters.

    Returns:
        The derivatives, shape (n_residuals, n_params).

    """
    h = 1 / (len(x) + 1)
    t = np.arange(1, len(x) + 1) * h
    return 1.5 * h * _create_integreq_kernel(len(x)) * (x + t + 1) ** 2


def _create_integreq_kernel(dim: int) -> NDArray[np.float64]:
    """Create the weights of the discretized integral, shape (dim, dim)."""
    t = np.arange(1, dim + 1) / (dim + 1)
    row_t = t.reshape(-1, 1)
    return np.where(t <= row_t, (1 - row_t) * t, row_t * (1 - t))


@mark.least_squares
@dataclass(frozen=True, eq=False)
class Msqrta(BenchmarkFunction):
    """The MSQRTA function from the CUTEst collection.

    Source: Problems 201 and 204 in Buckley (1989). Original definition in CUTEst:

    - `MSQRTA.SIF <https://bitbucket.org/optrove/sif/src/master/MSQRTA.SIF>`_
    - `MSQRTB.SIF <https://bitbucket.org/optrove/sif/src/master/MSQRTB.SIF>`_

    """

    matrix: NDArray[np.float64]
    """The matrix whose square root is searched, shape (m, m). The number of parameters
    is m**2."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _msqrta(x, matrix=self.matrix)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_msqrta_jac, matrix=self.matrix)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_msqrta_gradient, matrix=self.matrix)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params == self.matrix.size


def _msqrta(x: NDArray[np.float64], matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    xmat = x.reshape(matrix.shape)
    return (xmat @ xmat - matrix).flatten()


def _msqrta_jac(
    x: NDArray[np.float64], matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    xmat = x.reshape(matrix.shape)
    rows, columns = (arr.flatten() for arr in np.indices(matrix.shape))
    return _calculate_jac_of_matrix_products(xmat, xmat, rows, columns)


def _msqrta_gradient(
    x: NDArray[np.float64], matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    xmat = x.reshape(matrix.shape)
    fmat = xmat @ xmat - matrix
    return 2 * (fmat @ xmat.T + xmat.T @ fmat).flatten()


@mark.least_squares
@dataclass(frozen=True)
class Penalty1(BenchmarkFunction):
    """The PENALTY1 function from the CUTEst collection.

    Source: Problem 23 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `PENALTY1.SIF <https://bitbucket.org/optrove/sif/src/master/PENALTY1.SIF>`_

    """

    a: float = 1e-5
    """Scaling factor. All residuals except the last are multiplied by its square
    root."""

    differentiable = True
    convex = False
    # All stationary points except the global minimum are saddle points. This requires
    # at least two parameters.
    multimodal = False
    min_n_params = 2

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _penalty_1(x, a=self.a)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_penalty_1_jac, a=self.a)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_penalty_1_gradient, a=self.a)
        return None


def _penalty_1(x: NDArray[np.float64], a: float) -> NDArray[np.float64]:
    fvec = np.sqrt(a) * (x - 1)
    fvec = np.concatenate([fvec, [x @ x - 1 / 4]])
    return fvec


def _penalty_1_jac(x: NDArray[np.float64], a: float) -> NDArray[np.float64]:
    return np.vstack([np.sqrt(a) * np.eye(len(x)), 2 * x])


def _penalty_1_gradient(x: NDArray[np.float64], a: float) -> NDArray[np.float64]:
    return 2 * a * (x - 1) + 4 * (x @ x - 1 / 4) * x


@mark.least_squares
@dataclass(frozen=True)
class Penalty2(BenchmarkFunction):
    """The PENALTY2 function from the CUTEst collection.

    Source: Problem 24 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `PENLT2NE.SIF <https://bitbucket.org/optrove/sif/src/master/PENLT2NE.SIF>`_

    """

    a: float = 1e-10
    """Scaling factor. All residuals except the first and the last are multiplied by
    its square root."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _penalty_2(x, a=self.a)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_penalty_2_jac, a=self.a)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_penalty_2_gradient, a=self.a)
        return None


def _penalty_2(x: NDArray[np.float64], a: float) -> NDArray[np.float64]:
    dim_in = len(x)
    y = np.exp(np.arange(1, 2 * dim_in + 1) / 10) + np.exp(np.arange(2 * dim_in) / 10)
    fvec = np.zeros(2 * dim_in)
    fvec[0] = x[0] - 0.2
    fvec[1:dim_in] = np.sqrt(a) * (
        np.exp(x[1:] / 10) + np.exp(x[:-1] / 10) - y[1:dim_in]
    )
    fvec[dim_in:-1] = np.sqrt(a) * (np.exp(x[1:] / 10) - np.exp(-1 / 10))
    fvec[-1] = (np.arange(1, dim_in + 1)[::-1] * x**2).sum() - 1
    return fvec


def _penalty_2_jac(x: NDArray[np.float64], a: float) -> NDArray[np.float64]:
    dim_in = len(x)
    i = np.arange(1, dim_in)
    exp_deriv = np.sqrt(a) / 10 * np.exp(x / 10)
    jac = np.zeros((2 * dim_in, dim_in))
    jac[0, 0] = 1
    jac[i, i] = exp_deriv[1:]
    jac[i, i - 1] = exp_deriv[:-1]
    jac[dim_in - 1 + i, i] = exp_deriv[1:]
    jac[-1] = 2 * np.arange(dim_in, 0, -1) * x
    return jac


def _penalty_2_gradient(x: NDArray[np.float64], a: float) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = _penalty_2(x, a=a)
    exp_deriv = np.sqrt(a) / 10 * np.exp(x / 10)
    gradient = 2 * np.arange(dim_in, 0, -1) * x * fvec[-1]
    gradient[0] += fvec[0]
    gradient[1:] += exp_deriv[1:] * (fvec[1:dim_in] + fvec[dim_in:-1])
    gradient[:-1] += exp_deriv[:-1] * fvec[1:dim_in]
    return 2 * gradient


@mark.least_squares
@dataclass(frozen=True)
class Vardimne(BenchmarkFunction):
    """The VARDIMNE function from the CUTEst collection.

    Source: Problem 25 in More, Garbow and Hillstrom (1981). Original definition in
    CUTEst:

    - `VARDIMNE.SIF <https://bitbucket.org/optrove/sif/src/master/VARDIMNE.SIF>`_

    """

    differentiable = True
    convex = True
    multimodal = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _vardimne(x)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return _vardimne_jac
        if solver_type == AggregationLevel.SCALAR:
            return _vardimne_gradient
        return None


def _vardimne(x: NDArray[np.float64]) -> NDArray[np.float64]:
    dim_in = len(x)
    fvec = np.zeros(dim_in + 2)
    fvec[:-2] = x - 1
    fvec[-2] = (np.arange(1, dim_in + 1) * (x - 1)).sum()
    fvec[-1] = ((np.arange(1, dim_in + 1) * (x - 1)).sum()) ** 2
    return fvec


def _vardimne_jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
    i = np.arange(1, len(x) + 1)
    return np.vstack([np.eye(len(x)), i, 2 * (i @ (x - 1)) * i])


def _vardimne_gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
    i = np.arange(1, len(x) + 1)
    weighted_sum = i @ (x - 1)
    return 2 * (x - 1) + (2 * weighted_sum + 4 * weighted_sum**3) * i


@mark.least_squares
@dataclass(frozen=True)
class Yatpsq1(BenchmarkFunction):
    """The YATP1SQ function from the CUTEst collection.

    Source: An idea by Toint, defined in CUTEst. Original definition in CUTEst:

    - `YATP1CNE.SIF <https://bitbucket.org/optrove/sif/src/master/YATP1CNE.SIF>`_

    The multipliers belong to the rows and columns of the matrix, as in the corrected
    version of the problem, YATP1CNE.

    """

    dim_in: int
    """The number of rows and columns of the matrix in the parameters. The number of
    parameters is dim_in**2 + 2 * dim_in."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _yatpsq_1(x, dim_in=self.dim_in)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_yatpsq_1_jac, dim_in=self.dim_in)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_yatpsq_1_gradient, dim_in=self.dim_in)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params == self.dim_in**2 + 2 * self.dim_in


def _yatpsq_1(x: NDArray[np.float64], dim_in: int) -> NDArray[np.float64]:
    xvec = x[: dim_in**2]
    xvec = xvec.reshape((dim_in, dim_in))
    yvec = x[dim_in**2 : dim_in**2 + dim_in]
    zvec = x[dim_in**2 + dim_in : dim_in**2 + 2 * dim_in]
    fvec = np.zeros((dim_in, dim_in), dtype=np.float64)
    for i in range(dim_in):
        for j in range(dim_in):
            fvec[i, j] = (
                xvec[i, j] ** 3
                - 10 * xvec[i, j] ** 2
                - (yvec[i] + zvec[j])
                * (xvec[i, j] * np.cos(xvec[i, j]) - np.sin(xvec[i, j]))
            )
    fvec = fvec.flatten()
    temp = (np.sin(xvec) / xvec).sum(axis=0) - 1
    fvec = np.concatenate((fvec, temp))
    temp = (np.sin(xvec) / xvec).sum(axis=1) - 1
    fvec = np.concatenate((fvec, temp))
    return fvec


def _yatpsq_1_jac(x: NDArray[np.float64], dim_in: int) -> NDArray[np.float64]:
    return _create_yatpsq_jac(*_calculate_yatpsq_1_derivatives(x, dim_in=dim_in))


def _yatpsq_1_gradient(x: NDArray[np.float64], dim_in: int) -> NDArray[np.float64]:
    return _calculate_yatpsq_gradient(
        _yatpsq_1(x, dim_in=dim_in),
        *_calculate_yatpsq_1_derivatives(x, dim_in=dim_in),
    )


def _calculate_yatpsq_1_derivatives(
    x: NDArray[np.float64], dim_in: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Calculate the derivatives of the terms that belong to each matrix entry.

    Args:
        x: The parameters.
        dim_in: The number of rows and columns of the matrix in the parameters.

    Returns:
        Three arrays of shape (dim_in, dim_in):
        - The derivative of the residual of each entry with respect to the entry.
        - The derivative of the residual of each entry with respect to the multiplier of
          its row, which is also the derivative with respect to that of its column.
        - The derivative of the terms in the row and column sums.

    """
    xmat = x[: dim_in**2].reshape(dim_in, dim_in)
    multipliers = x[dim_in**2 : -dim_in].reshape(-1, 1) + x[-dim_in:]
    sin, cos = np.sin(xmat), np.cos(xmat)
    wrt_entry = 3 * xmat**2 - 20 * xmat + multipliers * xmat * sin
    wrt_multiplier = sin - xmat * cos
    wrt_entry_in_sums = cos / xmat - sin / xmat**2
    return wrt_entry, wrt_multiplier, wrt_entry_in_sums


def _create_yatpsq_jac(
    wrt_entry: NDArray[np.float64],
    wrt_multiplier: NDArray[np.float64],
    wrt_entry_in_sums: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Create the jacobian of a YATPSQ function.

    Args:
        wrt_entry: See ``_calculate_yatpsq_1_derivatives``.
        wrt_multiplier: See ``_calculate_yatpsq_1_derivatives``.
        wrt_entry_in_sums: See ``_calculate_yatpsq_1_derivatives``.

    Returns:
        The jacobian, shape (dim_in**2 + 2 * dim_in, dim_in**2 + 2 * dim_in).

    """
    dim = len(wrt_entry)
    n_entries = dim**2
    entry = np.arange(n_entries)
    row, column = (arr.flatten() for arr in np.indices((dim, dim)))
    jac = np.zeros((n_entries + 2 * dim, n_entries + 2 * dim))
    jac[entry, entry] = wrt_entry.flatten()
    jac[entry, n_entries + row] = wrt_multiplier.flatten()
    jac[entry, n_entries + dim + column] = wrt_multiplier.flatten()
    jac[n_entries + column, entry] = wrt_entry_in_sums.flatten()
    jac[n_entries + dim + row, entry] = wrt_entry_in_sums.flatten()
    return jac


def _calculate_yatpsq_gradient(
    fvec: NDArray[np.float64],
    wrt_entry: NDArray[np.float64],
    wrt_multiplier: NDArray[np.float64],
    wrt_entry_in_sums: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the gradient of the sum of squares of a YATPSQ function.

    Args:
        fvec: The residuals.
        wrt_entry: See ``_calculate_yatpsq_1_derivatives``.
        wrt_multiplier: See ``_calculate_yatpsq_1_derivatives``.
        wrt_entry_in_sums: See ``_calculate_yatpsq_1_derivatives``.

    Returns:
        The gradient, shape (dim_in**2 + 2 * dim_in,).

    """
    dim = len(wrt_entry)
    fmat = fvec[: dim**2].reshape(dim, dim)
    column_sums = fvec[dim**2 : -dim]
    row_sums = fvec[-dim:].reshape(-1, 1)
    entries = wrt_entry * fmat + wrt_entry_in_sums * (column_sums + row_sums)
    multipliers = wrt_multiplier * fmat
    return 2 * np.concatenate(
        [entries.flatten(), multipliers.sum(axis=1), multipliers.sum(axis=0)]
    )


@mark.least_squares
@dataclass(frozen=True)
class Yatpsq2(BenchmarkFunction):
    """The YATP2SQ function from the CUTEst collection.

    Source: An idea by Toint, defined in CUTEst. Original definition in CUTEst:

    - `YATP2CNE.SIF <https://bitbucket.org/optrove/sif/src/master/YATP2CNE.SIF>`_

    The multipliers belong to the rows and columns of the matrix, as in the corrected
    version of the problem, YATP2CNE.

    """

    dim_in: int
    """The number of rows and columns of the matrix in the parameters. The number of
    parameters is dim_in**2 + 2 * dim_in."""

    differentiable = True
    convex = False

    def fun(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _yatpsq_2(x, dim_in=self.dim_in)

    def jac(self, solver_type: AggregationLevel) -> DerivativeFunction | None:
        if solver_type == AggregationLevel.LEAST_SQUARES:
            return partial(_yatpsq_2_jac, dim_in=self.dim_in)
        if solver_type == AggregationLevel.SCALAR:
            return partial(_yatpsq_2_gradient, dim_in=self.dim_in)
        return None

    def supports_n_params(self, n_params: int) -> bool:
        return n_params == self.dim_in**2 + 2 * self.dim_in


def _yatpsq_2(x: NDArray[np.float64], dim_in: int) -> NDArray[np.float64]:
    xvec = x[: dim_in**2]
    xvec = xvec.reshape((dim_in, dim_in))
    yvec = x[dim_in**2 : dim_in**2 + dim_in]
    zvec = x[dim_in**2 + dim_in : dim_in**2 + 2 * dim_in]
    fvec = np.zeros((dim_in, dim_in), dtype=np.float64)
    for i in range(dim_in):
        for j in range(dim_in):
            fvec[i, j] = xvec[i, j] - (yvec[i] + zvec[j]) * (1 + np.cos(xvec[i, j])) - 1
    fvec = fvec.flatten()
    temp = (np.sin(xvec) + xvec).sum(axis=0) - 1
    fvec = np.concatenate((fvec, temp))
    temp = (np.sin(xvec) + xvec).sum(axis=1) - 1
    fvec = np.concatenate((fvec, temp))
    return fvec


def _yatpsq_2_jac(x: NDArray[np.float64], dim_in: int) -> NDArray[np.float64]:
    return _create_yatpsq_jac(*_calculate_yatpsq_2_derivatives(x, dim_in=dim_in))


def _yatpsq_2_gradient(x: NDArray[np.float64], dim_in: int) -> NDArray[np.float64]:
    return _calculate_yatpsq_gradient(
        _yatpsq_2(x, dim_in=dim_in),
        *_calculate_yatpsq_2_derivatives(x, dim_in=dim_in),
    )


def _calculate_yatpsq_2_derivatives(
    x: NDArray[np.float64], dim_in: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Calculate the derivatives of the terms that belong to each matrix entry.

    The arguments and returns are the same as in ``_calculate_yatpsq_1_derivatives``.

    """
    xmat = x[: dim_in**2].reshape(dim_in, dim_in)
    multipliers = x[dim_in**2 : -dim_in].reshape(-1, 1) + x[-dim_in:]
    wrt_entry = 1 + multipliers * np.sin(xmat)
    wrt_multiplier = -1 - np.cos(xmat)
    wrt_entry_in_sums = np.cos(xmat) + 1
    return wrt_entry, wrt_multiplier, wrt_entry_in_sums


def get_solution_msqrta(dim_in: int, flag: int = 1) -> NDArray[np.float64]:
    """Get the matrix whose square is the target matrix of the MSQRT problems.

    Args:
        dim_in: The number of rows and columns.
        flag: 1 for the problem MSQRTA, 2 for MSQRTB, where one entry is zero.

    Returns:
        The matrix, shape (dim_in, dim_in).

    """
    out = np.sin(np.arange(1, dim_in**2 + 1) ** 2).reshape(dim_in, dim_in)
    if flag == 2:
        out[2, 0] = 0
    return out


def get_start_points_msqrta(dim_in, flag=1):
    # The subtracted part does not contain the zero of MSQRTB.
    start = get_solution_msqrta(dim_in, flag) - 0.8 * get_solution_msqrta(dim_in)
    return start.flatten().tolist()


def get_start_points_bdvalues(n, a=1):
    h = 1 / (n + 1)
    x = np.zeros(n)
    for i in range(n):
        x[i] = (i + 1) * h * ((i + 1) * h - 1)
    return (x * a).tolist()


def get_start_points_spmsqrt(m):
    b = np.zeros((m, m))
    b[0, 0] = np.sin(1)
    b[0, 1] = np.sin(4)
    k = 2
    for i in range(1, m - 1):
        k += 1
        b[i, i - 1] = np.sin(k**2)
        k += 1
        b[i, i] = np.sin(k**2)
        k += 1
        b[i, i + 1] = np.sin(k**2)
    k += 1
    b[-1, -2] = np.sin(k**2)
    k += 1
    b[-1, -1] = np.sin(k**2)

    x = np.zeros((m, m))
    x[:, :2] = 0.2 * b[:, :2]
    x[1:-1, :-2] = 0.2 * b[1:-1, :-2]
    x[1:-1, 1:-1] = 0.2 * b[1:-1, 1:-1]
    x[1:-1, 2:] = 0.2 * b[1:-1, 2:]
    x[-1, -2:] = 0.2 * b[-1, -2:]

    x_out = x[x != 0]

    return x_out.tolist()


def get_start_points_qr3d(m):
    r = np.diag(2 * np.arange(1, m + 1) / m, 0) + np.diag((1 - np.arange(1, m)) / m, 1)
    r[0, 1] = 0
    r[-1, -1] = 2 * m
    return np.concatenate([np.eye(m).flatten(), r[np.triu_indices_from(r)]]).tolist()


def get_start_points_qr3dbd(m):
    r = np.diag(2 * np.arange(1, m + 1) / m, 0) + np.diag((1 - np.arange(1, m)) / m, 1)
    r[0, 1] = 0
    r[-1, -1] = 2 * m
    return np.concatenate(
        [np.eye(m).flatten(), r[0, :-2], r[1, 1:-1], r[2, 2:], r[3, 3:], [r[4, 4]]]
    ).tolist()


def get_start_points_hydcar20():
    x = [
        0.0,
        0.3,
        0.1,
        0.0,
        0.3,
        0.9,
        0.01,
        0.3,
        0.9,
        0.02,
        0.4,
        0.8,
        0.05,
        0.4,
        0.8,
        0.07,
        0.45,
        0.8,
        0.09,
        0.5,
        0.7,
        0.1,
        0.5,
        0.7,
        0.15,
        0.5,
        0.6,
        0.2,
        0.5,
        0.6,
        0.25,
        0.6,
        0.5,
        0.3,
        0.6,
        0.5,
        0.35,
        0.6,
        0.5,
        0.4,
        0.6,
        0.4,
        0.4,
        0.7,
        0.4,
        0.42,
        0.7,
        0.3,
        0.45,
        0.75,
        0.3,
        0.45,
        0.75,
        0.2,
        0.5,
        0.8,
        0.1,
        0.5,
        0.8,
        0.0,
    ]
    return x + [100] * 20 + [300] * 19


def get_start_points_hydcar6():
    x = [
        0.0,
        0.2,
        0.9,
        0.0,
        0.2,
        0.8,
        0.05,
        0.3,
        0.8,
        0.1,
        0.3,
        0.6,
        0.3,
        0.5,
        0.3,
        0.6,
        0.6,
        0.0,
    ]
    return x + [100] * 6 + [300] * 5


def get_start_points_methanb8():
    return [
        107.47,
        0.09203,
        0.908,
        102.4,
        0.1819,
        0.8181,
        97.44,
        0.284,
        0.716,
        96.3,
        0.3051,
        0.6949,
        93.99,
        0.3566,
        0.6434,
        89.72,
        0.468,
        0.532,
        83.71,
        0.6579,
        0.3421,
        78.31,
        0.8763,
        0.1237,
        886.37,
        910.01,
        922.52,
        926.46,
        935.56,
        952.83,
        975.73,
    ]


def get_start_points_methanl8():
    return [
        120,
        0.09203,
        0.908,
        110,
        0.1819,
        0.8181,
        100,
        0.284,
        0.716,
        88,
        0.3051,
        0.6949,
        86,
        0.3566,
        0.6434,
        84,
        0.468,
        0.532,
        80,
        0.6579,
        0.3421,
        76,
        0.8763,
        0.1237,
        886.37,
        910.01,
        922.52,
        926.46,
        935.56,
        952.83,
        975.73,
    ]


solution_x_bdvalues = [
    -0.00501717,
    -0.00998312,
    -0.01489709,
    -0.01975833,
    -0.02456605,
    -0.02931945,
    -0.03401771,
    -0.03866001,
    -0.0432455,
    -0.04777331,
    -0.05224255,
    -0.05665232,
    -0.0610017,
    -0.06528975,
    -0.06951549,
    -0.07367795,
    -0.07777612,
    -0.08180898,
    -0.08577546,
    -0.08967451,
    -0.09350501,
    -0.09726585,
    -0.10095589,
    -0.10457394,
    -0.10811881,
    -0.11158927,
    -0.11498406,
    -0.1183019,
    -0.12154147,
    -0.12470143,
    -0.1277804,
    -0.13077697,
    -0.13368969,
    -0.1365171,
    -0.13925766,
    -0.14190984,
    -0.14447205,
    -0.14694265,
    -0.14931997,
    -0.15160232,
    -0.15378794,
    -0.15587503,
    -0.15786175,
    -0.15974621,
    -0.16152647,
    -0.16320056,
    -0.16476642,
    -0.16622197,
    -0.16756507,
    -0.1687935,
    -0.16990502,
    -0.17089728,
    -0.17176792,
    -0.17251447,
    -0.17313443,
    -0.1736252,
    -0.17398413,
    -0.17420848,
    -0.17429545,
    -0.17424214,
    -0.17404559,
    -0.17370274,
    -0.17321044,
    -0.17256546,
    -0.17176447,
    -0.17080403,
    -0.16968062,
    -0.16839059,
    -0.16693019,
    -0.16529558,
    -0.16348276,
    -0.16148763,
    -0.15930595,
    -0.15693338,
    -0.15436539,
    -0.15159735,
    -0.14862447,
    -0.14544178,
    -0.14204417,
    -0.13842638,
    -0.13458293,
    -0.13050819,
    -0.12619633,
    -0.12164132,
    -0.11683693,
    -0.1117767,
    -0.10645396,
    -0.10086179,
    -0.09499304,
    -0.0888403,
    -0.08239586,
    -0.07565179,
    -0.06859981,
    -0.06123136,
    -0.05353755,
    -0.04550917,
    -0.03713662,
    -0.02840998,
    -0.01931889,
    -0.00985262,
]

solution_x_bratu_2d = [
    0.07234633,
    0.11814877,
    0.1459185,
    0.15914495,
    0.15914495,
    0.1459185,
    0.11814877,
    0.07234633,
    0.11814877,
    0.19875438,
    0.24923944,
    0.27361473,
    0.27361473,
    0.24923944,
    0.19875438,
    0.11814877,
    0.1459185,
    0.24923944,
    0.31530971,
    0.34753593,
    0.34753593,
    0.31530971,
    0.24923944,
    0.1459185,
    0.15914495,
    0.27361473,
    0.34753593,
    0.3837784,
    0.3837784,
    0.34753593,
    0.27361473,
    0.15914495,
    0.15914495,
    0.27361473,
    0.34753593,
    0.3837784,
    0.3837784,
    0.34753593,
    0.27361473,
    0.15914495,
    0.1459185,
    0.24923944,
    0.31530971,
    0.34753593,
    0.34753593,
    0.31530971,
    0.24923944,
    0.1459185,
    0.11814877,
    0.19875438,
    0.24923944,
    0.27361473,
    0.27361473,
    0.24923944,
    0.19875438,
    0.11814877,
    0.07234633,
    0.11814877,
    0.1459185,
    0.15914495,
    0.15914495,
    0.1459185,
    0.11814877,
    0.07234633,
]

solution_x_bratu_2d_t = [
    0.1933024,
    0.33566336,
    0.43355494,
    0.48428111,
    0.48428111,
    0.43355494,
    0.33566336,
    0.1933024,
    0.33566336,
    0.59839893,
    0.78485783,
    0.88316504,
    0.88316504,
    0.78485783,
    0.59839893,
    0.33566336,
    0.43355494,
    0.78485783,
    1.04056365,
    1.17766089,
    1.17766089,
    1.04056365,
    0.78485783,
    0.43355494,
    0.48428111,
    0.88316504,
    1.17766089,
    1.33720634,
    1.33720634,
    1.17766089,
    0.88316504,
    0.48428111,
    0.48428111,
    0.88316504,
    1.17766089,
    1.33720634,
    1.33720634,
    1.17766089,
    0.88316504,
    0.48428111,
    0.43355494,
    0.78485783,
    1.04056365,
    1.17766089,
    1.17766089,
    1.04056365,
    0.78485783,
    0.43355494,
    0.33566336,
    0.59839893,
    0.78485783,
    0.88316504,
    0.88316504,
    0.78485783,
    0.59839893,
    0.33566336,
    0.1933024,
    0.33566336,
    0.43355494,
    0.48428111,
    0.48428111,
    0.43355494,
    0.33566336,
    0.1933024,
]


solution_x_bratu_3d = [
    0.247621786828177,
    0.31355536616003,
    0.247621786828177,
    0.31355536616003,
    0.401937351650493,
    0.31355536616003,
    0.247621786828177,
    0.31355536616003,
    0.247621786828177,
    0.31355536616003,
    0.401937351650493,
    0.31355536616003,
    0.401937351650493,
    0.521389058573803,
    0.401937351650493,
    0.31355536616003,
    0.401937351650493,
    0.31355536616003,
    0.247621786828177,
    0.31355536616003,
    0.247621786828177,
    0.31355536616003,
    0.401937351650493,
    0.31355536616003,
    0.247621786828177,
    0.31355536616003,
    0.247621786828177,
]

solution_x_broydn_3d = [
    -0.57076119,
    -0.68191013,
    -0.70248602,
    -0.70626058,
    -0.70695185,
    -0.70707842,
    -0.70710159,
    -0.70710583,
    -0.70710661,
    -0.70710675,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710678,
    -0.70710677,
    -0.70710675,
    -0.70710669,
    -0.70710654,
    -0.70710612,
    -0.70710498,
    -0.70710185,
    -0.70709332,
    -0.70707001,
    -0.70700634,
    -0.70683248,
    -0.70635771,
    -0.70506153,
    -0.7015252,
    -0.69189463,
    -0.66579752,
    -0.59603531,
    -0.4164123,
]


solution_x_broydn_bd = [
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    0.00000000e00,
    -0.00000000e00,
    -0.00000000e00,
    -1.00000000e-10,
    -2.00000000e-10,
    -2.00000000e-10,
    -1.00000000e-10,
    4.00000000e-10,
    1.40000000e-09,
    3.00000000e-09,
    4.60000000e-09,
    4.70000000e-09,
    -1.00000000e-10,
    -1.43000000e-08,
    -4.23000000e-08,
    -8.25000000e-08,
    -1.17600000e-07,
    -1.00700000e-07,
    5.54000000e-08,
    4.68300000e-07,
    1.22420000e-06,
    2.22540000e-06,
    2.92120000e-06,
    1.96990000e-06,
    -2.95480000e-06,
    -1.47187000e-05,
    -3.48246000e-05,
    -5.90960000e-05,
    -7.05915000e-05,
    -3.15647000e-05,
    1.19032300e-04,
    4.48647900e-04,
    9.73368600e-04,
    1.53772420e-03,
    1.63273940e-03,
    2.14717600e-04,
    -4.30681910e-03,
    -1.36127680e-02,
    -2.81043041e-02,
    -4.39233903e-02,
    -4.73306566e-02,
    -8.45337580e-03,
    1.04321937e-01,
    2.74938066e-01,
    4.54655029e-01,
    6.22031184e-01,
    7.74293819e-01,
    9.11375485e-01,
    1.03226579e00,
    1.13635201e00,
    1.22498498e00,
    1.30019836e00,
    1.36374913e00,
    1.41711415e00,
    1.46168952e00,
    1.49882961e00,
    1.52972625e00,
    1.55537824e00,
    1.57663224e00,
    1.59421664e00,
    1.60875287e00,
    1.62076049e00,
    1.63067143e00,
    1.63884538e00,
    1.64557503e00,
    1.65102930e00,
    1.65461538e00,
    1.64858082e00,
    1.55247986e00,
]

solution_x_freurone = [
    4.98310044308101,
    4.0010560132142,
    4.01770428394153,
    4.01742485251699,
    4.01742954339276,
    4.01742946464624,
    4.01742946596817,
    4.01742946594598,
    4.01742946594635,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594634,
    4.01742946594635,
    4.01742946594633,
    4.01742946594732,
    4.01742946588807,
    4.0174294694176,
    4.01742925916582,
    4.01744178368682,
    4.01669559755661,
]


solution_x_integreq = [
    -0.00492569804815453,
    -0.00980164605906263,
    -0.0146270940198499,
    -0.0194012767663716,
    -0.0241234135986762,
    -0.0287927078846965,
    -0.033408346651749,
    -0.037969500165398,
    -0.0424753214952294,
    -0.0469249460670544,
    -0.051317491201048,
    -0.0556520556353019,
    -0.0599277190342542,
    -0.06414354148143,
    -0.068298562955908,
    -0.0723918027918994,
    -0.076422259120801,
    -0.080388908295054,
    -0.0842907042931155,
    -0.0881265781048134,
    -0.0918954370963283,
    -0.0955961643540083,
    -0.0992276180061908,
    -0.102788630522165,
    -0.106278007987373,
    -0.109694529353899,
    -0.113036945665269,
    -0.116303979254518,
    -0.11949432291444,
    -0.122606639038908,
    -0.125639558734052,
    -0.128591680898084,
    -0.131461571268438,
    -0.134247761434901,
    -0.136948747817272,
    -0.139562990606087,
    -0.142088912664811,
    -0.144524898391885,
    -0.146869292540878,
    -0.149120398996946,
    -0.151276479507694,
    -0.153335752366458,
    -0.15529639104589,
    -0.157156522779665,
    -0.15891422708999,
    -0.16056753425848,
    -0.162114423737849,
    -0.163552822501718,
    -0.164880603329724,
    -0.166095583024931,
    -0.167195520560423,
    -0.168178115151761,
    -0.169041004251832,
    -0.16978176146441,
    -0.170397894372567,
    -0.170886842277846,
    -0.171245973845891,
    -0.171472584653989,
    -0.171563894635716,
    -0.171517045417624,
    -0.171329097542604,
    -0.170997027574264,
    -0.170517725076324,
    -0.169887989460693,
    -0.169104526697525,
    -0.168163945880136,
    -0.167062755637273,
    -0.165797360384754,
    -0.164364056408018,
    -0.162759027766641,
    -0.160978342011285,
    -0.159017945702989,
    -0.156873659724079,
    -0.154541174369305,
    -0.152016044205087,
    -0.14929368268399,
    -0.146369356500728,
    -0.143238179675104,
    -0.139895107346345,
    -0.136334929262284,
    -0.13255226294573,
    -0.128541546519198,
    -0.124297031167916,
    -0.119812773219639,
    -0.11508262581836,
    -0.110100230167413,
    -0.104859006315751,
    -0.099352143459373,
    -0.0935725897278517,
    -0.0875130414237946,
    -0.0811659316807461,
    -0.0745234185025253,
    -0.067577372144285,
    -0.0603193617926325,
    -0.0527406414989671,
    -0.0448321353167252,
    -0.0365844215894749,
    -0.0279877163327132,
    -0.0190318556477896,
    -0.00970627710154508,
]

solution_x_penalty2 = [
    1.00248452e-01,
    -1.60000000e-09,
    -1.40000000e-09,
    -1.50000000e-09,
    -1.00000000e-09,
    -9.00000000e-10,
    -8.00000000e-10,
    -6.00000000e-10,
    -1.20000000e-09,
    -8.00000000e-10,
    -7.00000000e-10,
    -6.00000000e-10,
    -4.00000000e-10,
    -4.00000000e-10,
    -2.00000000e-10,
    -2.00000000e-10,
    -3.00000000e-10,
    -3.00000000e-10,
    -1.00000000e-10,
    -0.00000000e00,
    0.00000000e00,
    1.00000000e-10,
    1.00000000e-10,
    0.00000000e00,
    0.00000000e00,
    1.00000000e-10,
    1.00000000e-10,
    1.00000000e-10,
    -1.00000000e-10,
    -4.00000000e-10,
    -4.00000000e-10,
    -1.00000000e-09,
    -7.00000000e-10,
    -6.00000000e-10,
    -8.00000000e-10,
    -8.00000000e-10,
    -1.20000000e-09,
    -9.00000000e-10,
    -6.00000000e-10,
    -4.00000000e-10,
    -1.00000000e-10,
    2.00000000e-10,
    5.00000000e-10,
    1.00000000e-09,
    5.40000000e-09,
    2.20000000e-09,
    7.20000000e-09,
    8.50000000e-09,
    9.60000000e-09,
    1.00000000e-08,
    1.14000000e-08,
    5.80000000e-09,
    1.62000000e-08,
    1.82000000e-08,
    2.15000000e-08,
    2.35000000e-08,
    2.57000000e-08,
    2.90000000e-08,
    3.19000000e-08,
    3.09000000e-08,
    4.16000000e-08,
    4.66000000e-08,
    5.31000000e-08,
    6.20000000e-08,
    6.85000000e-08,
    7.99000000e-08,
    9.37000000e-08,
    1.08300000e-07,
    1.24300000e-07,
    1.46700000e-07,
    1.64900000e-07,
    1.87800000e-07,
    2.08200000e-07,
    2.40000000e-07,
    2.78900000e-07,
    3.24200000e-07,
    3.77700000e-07,
    4.22400000e-07,
    4.89200000e-07,
    5.68200000e-07,
    6.64900000e-07,
    7.72800000e-07,
    8.93500000e-07,
    1.05180000e-06,
    1.24180000e-06,
    1.46270000e-06,
    1.73540000e-06,
    2.06050000e-06,
    2.45940000e-06,
    2.96690000e-06,
    3.61230000e-06,
    4.44100000e-06,
    5.50230000e-06,
    6.96620000e-06,
    8.98120000e-06,
    1.18847000e-05,
    1.64570000e-05,
    2.42465000e-05,
    4.02062000e-05,
    4.21655000e-05,
]


solution_x_watson = [
    -0.00000000e00,
    1.00000000e00,
    -9.80000000e-09,
    3.33333416e-01,
    3.52440000e-06,
    1.33262416e-01,
    5.10786700e-04,
    5.27159393e-02,
    -4.88557280e-03,
    7.04208489e-02,
    -1.76310368e-01,
    3.59652497e-01,
    -3.34930081e-01,
    -1.06954704e-01,
    7.10806973e-01,
    -7.44769987e-01,
    1.39770112e-01,
    2.23466491e-01,
    -2.30955205e-02,
    -4.13852010e-03,
    -2.40655722e-01,
    2.11825083e-01,
    -7.89005230e-02,
    2.52472539e-02,
    5.33065585e-02,
    1.99652115e-01,
    -5.38278039e-01,
    2.27228847e-01,
    2.79127878e-01,
    -2.82103374e-01,
    7.20994063e-02,
]


solution_x_morebvne = [
    -0.00492569804815446,
    -0.0098016460590625,
    -0.0146270940198497,
    -0.0194012767663714,
    -0.0241234135986759,
    -0.0287927078846962,
    -0.0334083466517486,
    -0.0379695001653975,
    -0.0424753214952289,
    -0.0469249460670538,
    -0.0513174912010473,
    -0.0556520556353012,
    -0.0599277190342534,
    -0.0641435414814291,
    -0.068298562955907,
    -0.0723918027918985,
    -0.0764222591207999,
    -0.0803889082950529,
    -0.0842907042931143,
    -0.0881265781048122,
    -0.091895437096327,
    -0.095596164354007,
    -0.0992276180061894,
    -0.102788630522164,
    -0.106278007987371,
    -0.109694529353897,
    -0.113036945665268,
    -0.116303979254516,
    -0.119494322914438,
    -0.122606639038906,
    -0.125639558734051,
    -0.128591680898082,
    -0.131461571268436,
    -0.134247761434899,
    -0.13694874781727,
    -0.139562990606085,
    -0.142088912664809,
    -0.144524898391883,
    -0.146869292540876,
    -0.149120398996944,
    -0.151276479507692,
    -0.153335752366456,
    -0.155296391045888,
    -0.157156522779662,
    -0.158914227089988,
    -0.160567534258478,
    -0.162114423737847,
    -0.163552822501716,
    -0.164880603329722,
    -0.166095583024929,
    -0.167195520560421,
    -0.168178115151759,
    -0.16904100425183,
    -0.169781761464408,
    -0.170397894372565,
    -0.170886842277844,
    -0.171245973845889,
    -0.171472584653987,
    -0.171563894635714,
    -0.171517045417622,
    -0.171329097542602,
    -0.170997027574262,
    -0.170517725076322,
    -0.169887989460691,
    -0.169104526697523,
    -0.168163945880134,
    -0.167062755637272,
    -0.165797360384752,
    -0.164364056408016,
    -0.16275902776664,
    -0.160978342011284,
    -0.159017945702987,
    -0.156873659724077,
    -0.154541174369303,
    -0.152016044205085,
    -0.149293682683988,
    -0.146369356500727,
    -0.143238179675102,
    -0.139895107346344,
    -0.136334929262283,
    -0.132552262945729,
    -0.128541546519197,
    -0.124297031167915,
    -0.119812773219638,
    -0.115082625818359,
    -0.110100230167412,
    -0.10485900631575,
    -0.0993521434593723,
    -0.0935725897278511,
    -0.0875130414237941,
    -0.0811659316807456,
    -0.0745234185025249,
    -0.0675773721442846,
    -0.0603193617926322,
    -0.0527406414989667,
    -0.0448321353167249,
    -0.0365844215894746,
    -0.027987716332713,
    -0.0190318556477895,
    -0.00970627710154501,
]

solution_x_spmsqrt = [
    0.8414709848078964,
    -0.7568024953079281,
    0.41211848524175654,
    -0.2879033166650651,
    -0.13235175009777303,
    -0.991778853443116,
    -0.9537526527594719,
    0.9200260381967906,
    -0.6298879942744537,
    -0.5063656411097588,
    0.9988152247235795,
    -0.4910215938984694,
    -0.6019998676776046,
    0.9395300555699313,
    -0.9300948780045254,
    -0.9992080341070627,
    -0.026521020285755953,
    -0.40406521945636065,
    0.2793865543595699,
    -0.8509193596391765,
    0.923470012926003,
    0.1935029667421232,
    0.9364725475338365,
    -0.8859527784925296,
    0.176016272833866,
    -0.5291338443628917,
    0.14993681711330134,
    -0.9851359060614224,
    -0.8115681644677004,
    0.9978032744219705,
    -0.32153677367579575,
    -0.15853338004399595,
    0.9055399984980432,
    -0.10589758762554138,
    -0.21933702833760824,
    0.9956757929363228,
    -0.6701396839379524,
    -0.9055272090161384,
    0.45213333953209767,
    -0.8012247906768953,
    -0.24539810131000517,
    -0.9999908622413068,
    0.9851203677373821,
    0.7025150575473956,
    0.97049168633502,
    -0.9905826083622151,
    -0.4442747122315391,
    -0.9365254011824229,
    0.7333337958292518,
    -0.6501275235748957,
    -0.236456371968843,
    0.7902854647755708,
    0.4042582281073567,
    0.5663064119145462,
    0.346394965535536,
    0.6369471771360007,
    0.5590140193623636,
    0.6017832141649304,
    0.11508425966985522,
    -0.2620839590180966,
    0.9766556656643753,
    -0.9660321335212897,
    -0.9201559227267819,
    -0.5946419876082146,
    0.4278557468834321,
    0.9835224135737828,
    0.3296208750563675,
    -0.4117614029834671,
    -0.9965019983464922,
    -0.7736233386803075,
    0.9509241545016164,
    0.3635926207547267,
    0.7570979728966365,
    -0.20259269090077123,
    0.9997657290235363,
    0.9835006076878136,
    -0.7274941973722288,
    0.9535984876805766,
    0.9745271031531163,
    -0.5444763096196569,
    0.9767074399435044,
    0.8369692092360629,
    0.49052257006311906,
    -0.017099129324754637,
    -0.6155654443683672,
    0.6372259975359011,
    -0.7853724073864938,
    0.025888206258587287,
    -0.8648845336882347,
    0.8272184413093554,
    -0.23598771211618058,
    0.5221681399851388,
    -0.1941831363419754,
    0.963594168151382,
    0.714349265095485,
    -0.9904998832255181,
    0.06994035488705914,
    -0.1506818641899401,
    -0.6954738915705097,
    -0.3056143888882522,
]


solution_x_semicon2 = [
    -6.349124087002204e-18,
    -2.720672286121828e-18,
    -2.0494594670589808e-18,
    2.2161886201338454e-18,
    1.2316133510181184e-18,
    -3.2705004691851026e-18,
    -3.807751676148402e-18,
    3.4276320135398005e-18,
    2.2326202305653343e-18,
    -7.019626524587994e-18,
    -5.858568597552852e-18,
    -9.211616078255237e-18,
    -7.71770563976305e-18,
    -7.876848461287058e-18,
    -1.6000476267872514e-18,
    -1.734489564328033e-18,
    1.7775061650713925e-19,
    -5.073461303752388e-18,
    -7.328302750507605e-18,
    -3.1238828312289746e-18,
    5.980268474857619e-19,
    -1.6975325642760375e-18,
    4.937452418560979e-18,
    1.3511147727766607e-17,
    5.749609112964981e-17,
    1.801648085519756e-16,
    5.786887187854167e-16,
    1.878507150702686e-15,
    6.136128040698149e-15,
    2.0030487111145893e-14,
    6.534292422120726e-14,
    2.1313997714716273e-13,
    6.952358252095008e-13,
    2.2677726547784577e-12,
    7.39723184163866e-12,
    2.412907024826009e-11,
    7.870673668386567e-11,
    2.567338541527492e-10,
    8.374412732822885e-10,
    2.731653274793591e-09,
    8.910391477241349e-09,
    2.906484367660483e-08,
    9.480673285799459e-08,
    3.092504307341268e-07,
    1.008744689447865e-06,
    3.2904220583605265e-06,
    1.073297189268266e-05,
    3.500918292749676e-05,
    0.00011418868707255388,
    0.00037238836057455765,
    0.001213800218967423,
    0.003949812221062431,
    0.012784144445260801,
    0.040678780990535776,
    0.12303542035650665,
    0.32818258157808705,
    0.7151930120566522,
    1.2976206270033757,
    2.0761013706015463,
    3.050641312078585,
    4.221240463432072,
    5.587898824666944,
    7.1506163957832,
    8.90939317678084,
    10.864229167659865,
    13.015124368420274,
    15.362078779062067,
    17.905092399585243,
    20.644165229989806,
    23.57929727027575,
    26.71048852044308,
    30.037738980491792,
    33.56104865042189,
    37.28041753023337,
    41.19584561992624,
    45.30733291950049,
    49.61487942895613,
    54.118485148293146,
    58.81815007751155,
    63.71387421661134,
    68.80565756559251,
    74.09350012445506,
    79.577401893199,
    85.25736287182431,
    91.13338306033101,
    97.2054624587191,
    103.47360106698856,
    109.93779888513943,
    116.59805591317166,
    123.45437215108528,
    130.5067475988803,
    135.59853094786146,
    138.72972219802878,
    139.9003970309516,
    139.9942331482723,
    139.99967247706724,
    139.9999814190815,
    139.99999894593952,
    139.99999994020595,
    139.9999999966189,
]

solution_x_qr3d = [
    0.8944271909999159,
    0.39036002917941326,
    0.18505699313910443,
    0.095507370926703,
    0.0652019862276467,
    -0.4472135954999579,
    0.7807200583588265,
    0.3701139862782089,
    0.19101474185340606,
    0.13040397245529342,
    0,
    -0.4879500364742666,
    0.7402279725564178,
    0.3820294837068121,
    0.26080794491058684,
    0,
    0,
    -0.5299359348983446,
    0.7003873867958222,
    0.47814789900274257,
    0,
    0,
    0,
    -0.5638286020497468,
    0.8258918255501917,
    0.447213595499958,
    -0.35777087639996635,
    0.08944271909999157,
    0,
    0,
    0.8197560612767679,
    -0.7416840554408852,
    0.1951800145897066,
    0,
    1.132212330751066,
    -1.1439886848599183,
    0.31796156093900735,
    1.4188709070303882,
    -6.058518452574962,
    7.972029516100272,
]


solution_x_qr3dbd = [
    0.8944271909999159,
    0.3903600291794133,
    0.1850569931391044,
    0.09550737092670301,
    0.06520198622764671,
    -0.4472135954999579,
    0.7807200583588265,
    0.3701139862782088,
    0.19101474185340603,
    0.1304039724552934,
    0,
    -0.48795003647426655,
    0.7402279725564178,
    0.38202948370681217,
    0.26080794491058684,
    0,
    0,
    -0.5299359348983446,
    0.7003873867958221,
    0.4781478990027425,
    0,
    0,
    0,
    -0.5638286020497468,
    0.8258918255501917,
    0.447213595499958,
    -0.3577708763999664,
    0.08944271909999163,
    0.819756061276768,
    -0.7416840554408851,
    0.19518001458970657,
    1.1322123307510663,
    -1.1439886848599186,
    0.3179615609390067,
    1.4188709070303884,
    -6.058518452574962,
    7.972029516100272,
]


solution_x_luksan12 = [
    -2.62600588030018,
    6.89606094238629,
    1.52789231561081,
    1.54974411355406,
    2.29335517877171,
    1.63062088754005,
    1.58191762855584,
    2.32812447309556,
    1.62919356225225,
    1.58313350580239,
    2.33161810535617,
    1.62909020903071,
    1.58317776222877,
    2.33174650852734,
    1.62908641951488,
    1.58317937082997,
    2.33175117738131,
    1.62908628173727,
    1.58317942929526,
    2.3317513470751,
    1.62908627672963,
    1.58317943142021,
    2.33175135324269,
    1.62908627654763,
    1.58317943149744,
    2.33175135346685,
    1.62908627654101,
    1.58317943150024,
    2.331751353475,
    1.62908627654077,
    1.58317943150035,
    2.33175135347529,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654076,
    1.58317943150035,
    2.3317513534753,
    1.62908627654077,
    1.58317943150035,
    2.33175135347529,
    1.62908627654082,
    1.58317943150024,
    2.33175135347507,
    1.62908627654227,
    1.58317943149743,
    2.33175135346889,
    1.62908627658224,
    1.58317943141996,
    2.33175135329891,
    1.62908627768192,
    1.58317942928863,
    2.33175134862206,
    1.62908630793828,
    1.5831793706476,
    2.33175121994399,
    1.62908714040563,
    1.58317775721128,
    2.33174767951981,
    1.62911004393137,
    1.58313336799947,
    2.33165027109933,
    1.62973956686407,
    1.58191402858827,
    2.32897189280367,
    1.64659520353852,
    1.54978654721492,
    2.25645456970739,
    1.29110001054887,
    2.52659479410458,
    0.955798639971199,
]

solution_x_luksan13 = [
    1.31968506952352,
    1.60244842191859,
    2.24803309455039,
    1.35118471931914,
    1.64070016332401,
    2.32999069360185,
    1.35253158499729,
    1.64175331166881,
    2.33224825074161,
    1.35257268920744,
    1.64178953748319,
    2.33232594136238,
    1.35257408172471,
    1.64179071499387,
    2.3323284663288,
    1.35257412724014,
    1.64179075401732,
    2.33232855001172,
    1.35257412874574,
    1.64179075530219,
    2.33232855276698,
    1.35257412879535,
    1.64179075534458,
    2.3323285528579,
    1.35257412879698,
    1.64179075534598,
    2.33232855286089,
    1.35257412879704,
    1.64179075534603,
    2.33232855286099,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.332328552861,
    1.35257412879704,
    1.64179075534603,
    2.33232855286101,
    1.35257412879713,
    1.64179075534619,
    2.33232855286152,
    1.35257412879973,
    1.64179075535086,
    2.33232855287691,
    1.35257412887861,
    1.64179075549276,
    2.33232855334411,
    1.35257413127316,
    1.64179075978585,
    2.33232856747184,
    1.35257420361678,
    1.6417908908239,
    2.33232899932712,
    1.35257642102133,
    1.64179478622869,
    2.33234178043493,
    1.35264151080048,
    1.64191993892496,
    2.33275766452761,
    1.35481107564916,
    1.64508328119494,
    2.34283668302078,
    1.40415688474412,
    1.80553016408824,
    2.9288784385369,
    4.85524399713319,
    5.91486598986847,
]

solution_x_luksan14 = [
    -0.692015438465357,
    0.4736192819939741,
    1.2412079054782652,
    -0.4783782506182583,
    0.23882842116612296,
    1.094079486551747,
    -0.2641170714882838,
    0.08143516139066553,
    1.0679283525636625,
    -0.1494417718117012,
    0.033925047353142675,
    1.0809287152115696,
    -0.13657207013818243,
    0.02960520381904979,
    1.0827798919700173,
    -0.1362649003784561,
    0.029450043690314048,
    1.0828484754308758,
    -0.13625660575465595,
    0.029445194398704543,
    1.0828506279698982,
    -0.13625635947650283,
    0.029445045430998882,
    1.082850692128227,
    -0.13625634849900412,
    0.029445040594224484,
    1.0828506890538272,
    -0.13625634095713987,
    0.029445038872369666,
    1.0828506892763552,
    -0.1362563401019553,
    0.029445038661562405,
    1.0828506865668028,
    -0.1362563352007162,
    0.029445038297226032,
    1.0828506897645718,
    -0.1362563399662581,
    0.029445038930055314,
    1.0828506855121347,
    -0.13625633491870875,
    0.029445037517807717,
    1.0828506970059786,
    -0.13625635176495168,
    0.029445039882406293,
    1.0828506971123373,
    -0.13625635316124712,
    0.029445040472916795,
    1.0828506840532126,
    -0.13625633315729457,
    0.029445037711023858,
    1.0828506931348947,
    -0.13625634492000505,
    0.029445039530404147,
    1.082850698256033,
    -0.1362563552104686,
    0.029445040416000965,
    1.0828506949203678,
    -0.13625634915587218,
    0.02944504055043263,
    1.0828506838415628,
    -0.13625633328649378,
    0.029445037473531936,
    1.0828506996527274,
    -0.1362563547825522,
    0.029445040998217188,
    1.0828506836226952,
    -0.13625633328336106,
    0.029445037480123,
    1.0828506844275172,
    -0.13625633160755746,
    0.029445037363800216,
    1.0828506910381746,
    -0.13625634142989135,
    0.02944503900512941,
    1.0828506970833573,
    -0.13625635262199126,
    0.029445040274926663,
    1.0828506858747455,
    -0.13625633628442352,
    0.029445037869996665,
    1.0828506843744086,
    -0.13625633006537194,
    0.029445038276720837,
    1.082850772934407,
    -0.13625645049722282,
    0.029445066824156065,
    1.0828531756767654,
    -0.13625960631817075,
    0.029445905929758334,
    1.082930785041219,
    -0.13636157993795717,
    0.029472948037119334,
    1.0853841906187118,
    -0.13957177103726676,
    0.03033477911863786,
    0.9997884952922044,
    0.03012334667228848,
    0.03001755818766747,
]


solution_x_luksan15 = [
    -2.8128120376543353,
    1.2947106505184869,
    -2.81440005752448,
    0.5152023646747894,
    -2.0089506145318516,
    1.0515415361025104,
    -3.4386919581246973,
    0.5351040934480955,
    -1.6697901903837928,
    1.1273918094584376,
    -3.0058465049859246,
    0.5987020506877548,
    -2.1273657980099876,
    0.9192000873982219,
    -3.4535594653315687,
    0.5623710862956811,
    -1.9386092963220432,
    0.9821839081455959,
    -3.5093911936842477,
    0.5501687807342822,
    -2.1778372107639,
    0.9063872377904626,
    -3.424790911399904,
    0.5665652947300606,
    -2.279179522364104,
    0.8685030719682756,
    -3.145617106466628,
    0.6099286765580767,
    -1.9284952155742618,
    0.9691898205061202,
    -3.016417857801295,
    0.6212423706928658,
    -1.9216427599092167,
    0.9730403697373208,
    -3.285655214260605,
    0.5820210274753043,
    -2.1458132202272386,
    0.9058785725661358,
    -2.958575186535638,
    0.6348101011039402,
    -1.9602973787877798,
    0.952916227779147,
    -3.2178165098362,
    0.5944426358988449,
    -1.72911123316871,
    1.0594397548002128,
    -3.1978737322906863,
    0.5844520814478443,
    -1.7679802490196521,
    1.0524244273162242,
    -3.146733476316577,
    0.5902404606592925,
    -2.128977747267094,
    0.914704760106901,
    -3.2345320433357836,
    0.5920343641247361,
    -2.2610082037405834,
    0.8670334110534724,
    -3.4060367708426935,
    0.576246511012118,
    -2.355877477880136,
    0.8412164300993267,
    -3.081758650591148,
    0.6241626014976729,
    -1.6525049806156873,
    1.081267498611019,
    -2.963721310470893,
    0.6194531536445858,
    -1.506685332675987,
    1.1746494074889837,
    -2.9257857154408438,
    0.6141113169233168,
    -2.1021910871806577,
    0.9219352856117872,
    -3.3401105799593105,
    0.5774971684592886,
    -1.7547078621368493,
    1.0532221932141288,
    -3.3352090067149023,
    0.5658942245431572,
    -2.353376910071777,
    0.854027290091373,
    -3.2416948400866707,
    0.5965555845011213,
    -1.9356880509818681,
    0.9699374813403614,
    -3.292568634235838,
    0.580974296002741,
    -1.6861988438404256,
    1.0857879072493273,
    -3.1295933491980374,
    0.5904364080984017,
    -1.9200181272009214,
    0.9895807082139652,
    -3.2489040016986324,
    0.582149002451738,
    -0.5601900925614515,
    2.4870578822567175,
    -3.5588729390698672,
    -0.4666353059476335,
]

solution_x_luksan17 = [
    -0.8437781517444214,
    5.211601301412691,
    -0.8255686986099557,
    -1.1224808830025863,
    -0.9115016416553087,
    -1.0449996789508758,
    -0.8370067076638087,
    -1.1138351780732039,
    -0.8829775814636974,
    -1.0662539739396077,
    -1.0011441498985942,
    -0.9971962219303508,
    -0.9921060603499269,
    -1.0107562326286939,
    -0.9812584988122448,
    -1.0142511875210711,
    -0.9884985874862595,
    -1.0098353738374723,
    -0.9872157109718606,
    -1.0112133037704427,
    -0.9864952703702744,
    -1.0113724963264314,
    -0.9870842717327896,
    -1.011035340568662,
    -0.9869391605540793,
    -1.0111661235119436,
    -0.9868977564988685,
    -1.0111670258624144,
    -0.9869449215955661,
    -1.0111419398459263,
    -0.9869301696083717,
    -1.0111537677001405,
    -0.9869283405594838,
    -1.0111528331131907,
    -0.986932002795563,
    -1.0111510466790732,
    -0.9869305922818844,
    -1.0111520809826104,
    -0.9869305749770071,
    -1.011151923374323,
    -0.9869308492975264,
    -1.0111518042563021,
    -0.9869307203053385,
    -1.0111518914759727,
    -0.9869307309805547,
    -1.0111518713966636,
    -0.9869307504505271,
    -1.011151864732727,
    -0.9869307391816526,
    -1.0111518711394447,
    -0.986930743051711,
    -1.0111518679059937,
    -0.9869307405857761,
    -1.011151871272733,
    -0.9869307406810994,
    -1.0111518690271912,
    -0.9869307442357795,
    -1.0111518679286133,
    -0.9869307403926516,
    -1.0111518706700777,
    -0.9869307426486206,
    -1.011151868044014,
    -0.9869307395007838,
    -1.0111518726198288,
    -0.9869307376627915,
    -1.0111518716425005,
    -0.9869307459735903,
    -1.0111518650959377,
    -0.9869307441838526,
    -1.011151868558413,
    -0.9869307370598098,
    -1.011151873493444,
    -0.9869307388844694,
    -1.011151870953494,
    -0.9869307414667764,
    -1.0111518699114064,
    -0.9869307413827505,
    -1.0111518693727195,
    -0.9869307428780796,
    -1.0111518683864686,
    -0.986930742414142,
    -1.0111518688900905,
    -0.9869307423425782,
    -1.0111518687612688,
    -0.9869307388492422,
    -1.0111518725840953,
    -0.9869307379963231,
    -1.0111518716476386,
    -0.9869307390986436,
    -1.0111518722894763,
    -0.9869307349748873,
    -1.011151874864258,
    -0.986930740183915,
    -1.0111518696551045,
    -0.9869307419219207,
    -1.011151869862698,
    -0.9869307393375487,
    -1.0111518711716971,
    -0.98693074172968,
    -1.0111518690786507,
]

solution_x_luksan21 = [
    -6.07264927045648,
    -11.151658967748,
    -15.2816480286667,
    -18.5535263990642,
    -21.0887209355006,
    -23.018345013939,
    -24.4669618745188,
    -25.5434118989629,
    -26.3375248705411,
    -26.9205518476526,
    -27.3474453805929,
    -27.6597520894878,
    -27.8884399915235,
    -28.0563586335036,
    -28.1802450874537,
    -28.2722952317012,
    -28.341362636648,
    -28.3938572492308,
    -28.4344108748768,
    -28.4663657907885,
    -28.4921313515462,
    -28.5134431468817,
    -28.5315507715887,
    -28.5473535785821,
    -28.5614986735129,
    -28.5744515748455,
    -28.5865471236451,
    -28.5980261426164,
    -28.6090618226899,
    -28.6197787100824,
    -28.6302663659766,
    -28.6405891920813,
    -28.6507934974918,
    -28.6609125810026,
    -28.6709703859692,
    -28.6809841285264,
    -28.6909661874795,
    -28.7009254632346,
    -28.7108683549034,
    -28.7207994628254,
    -28.7307220936208,
    -28.7406386232152,
    -28.750550757687,
    -28.7604597205766,
    -28.7703663872167,
    -28.7802713808352,
    -28.7901751409791,
    -28.8000779717719,
    -28.8099800753037,
    -28.8198815738185,
    -28.8297825231354,
    -28.8396829187769,
    -28.8495826954774,
    -28.8594817200177,
    -28.8693797765987,
    -28.8792765431492,
    -28.8891715559651,
    -28.8990641588003,
    -28.9089534308168,
    -28.9188380854871,
    -28.9287163293475,
    -28.9385856650961,
    -28.9484426174193,
    -28.9582823514476,
    -28.9680981419553,
    -28.9778806350388,
    -28.9876168212292,
    -28.9972886073362,
    -29.0068708302935,
    -29.0163284950829,
    -29.0256129337506,
    -29.0346564643211,
    -29.0433649641943,
    -29.0516075445573,
    -29.0592021958414,
    -29.065895835345,
    -29.071336580196,
    -29.0750352280678,
    -29.0763117679713,
    -29.0742211477521,
    -29.0674503399078,
    -29.0541757743559,
    -29.0318661987265,
    -28.997010695439,
    -28.9447446348158,
    -28.8683375619645,
    -28.7584964746692,
    -28.6024264247551,
    -28.3825801459364,
    -28.0750247115053,
    -27.6473666667854,
    -27.056227233138,
    -26.2443786795287,
    -25.1378889399711,
    -23.6440249685037,
    -21.6512471899928,
    -19.0332487825259,
    -15.6591693241037,
    -11.4108173635088,
    -6.2035754432572,
]


solution_x_luksan22 = [
    -0.97154387675137,
    0.953024165946196,
    0.908229797626223,
    0.817114422644314,
    0.653812838412584,
    0.405982846069766,
    0.133821755632306,
    -0.0337511141278598,
    0.0225997564167346,
    -0.0143512698185003,
    0.00968711857228796,
    -0.00635565546794477,
    0.00426693547342202,
    -0.00282700991691245,
    0.00189116468099439,
    -0.00125750581638141,
    0.000839674690355434,
    -0.00055915467882348,
    0.000373038942861695,
    -0.000248570010189547,
    0.000165766947383764,
    -0.000110487209756852,
    7.36687677799925e-05,
    -4.91077652184875e-05,
    3.27406129106647e-05,
    -2.18261386826822e-05,
    1.45511747831737e-05,
    -9.70059827225496e-06,
    6.4671476471731e-06,
    -4.31139524588254e-06,
    2.87427972324324e-06,
    -1.91617926923906e-06,
    1.2774560514963e-06,
    -8.51635942949578e-07,
    5.67757928470575e-07,
    -3.78505004227248e-07,
    2.52336794557197e-07,
    -1.68224474116173e-07,
    1.12149674116577e-07,
    -7.47664384306263e-08,
    4.98442971672555e-08,
    -3.32295292758692e-08,
    2.21530204812326e-08,
    -1.47686798923846e-08,
    9.84578678534068e-09,
    -6.56385777226454e-09,
    4.37590521912325e-09,
    -2.91727012936541e-09,
    1.94484676034019e-09,
    -1.29656450359144e-09,
    8.64376337195305e-10,
    -5.76250890811312e-10,
    3.84167260830803e-10,
    -2.56111507091711e-10,
    1.70741004785085e-10,
    -1.13827336497948e-10,
    7.58848910099494e-11,
    -5.05899273349429e-11,
    3.37266182255322e-11,
    -2.24844121493634e-11,
    1.49896081000179e-11,
    -9.99307206648295e-12,
    6.66204804440923e-12,
    -4.44136536290043e-12,
    2.96091024195008e-12,
    -1.97394016129106e-12,
    1.31596010752865e-12,
    -8.77306738347639e-13,
    5.84871158894119e-13,
    -3.89914105921607e-13,
    2.59942737269918e-13,
    -1.73295158162941e-13,
    1.15530105416556e-13,
    -7.70200702395398e-14,
    5.13467134357973e-14,
    -3.42311422046743e-14,
    2.28207613409993e-14,
    -1.52138407008207e-14,
    1.01425601774453e-14,
    -6.76170635030985e-15,
    4.50780358155907e-15,
    -3.00520140973443e-15,
    2.00346613953204e-15,
    -1.33564189258483e-15,
    8.90424627735021e-16,
    -5.93611467507651e-16,
    3.95733551864851e-16,
    -2.638112281995e-16,
    1.75857442567382e-16,
    -1.17213230696482e-16,
    7.81045572749886e-17,
    -5.2013310065988e-17,
    3.4590947867982e-17,
    -2.29337436479707e-17,
    1.5098830035953e-17,
    -9.78038809659312e-18,
    6.09201083999813e-18,
    -3.41896872340242e-18,
    1.31575472737356e-18,
    -1.79421099187306e-19,
]


solution_x_hydcar20 = [
    2.52926401662351e-07,
    0.00194815770672846,
    0.998051589366869,
    1.04680162538054e-06,
    0.00381028548919729,
    0.996188667709177,
    4.22935490089801e-06,
    0.00721394296679494,
    0.992781827678304,
    1.69425394082134e-05,
    0.0134021776863456,
    0.986580879774246,
    6.74007647452423e-05,
    0.0245442056318194,
    0.975388393603435,
    0.00026535375554484,
    0.0442546784386988,
    0.955479967805756,
    0.00102604135110804,
    0.0780309465818651,
    0.920943012067027,
    0.00384529607440168,
    0.132701094172054,
    0.863453609753544,
    0.0136661368101423,
    0.212538943057044,
    0.773794920132813,
    0.0444912703502764,
    0.30852814742411,
    0.646980582225614,
    0.0495711333907382,
    0.418732625866344,
    0.531696240742917,
    0.055606211118913,
    0.549979616567725,
    0.394414172313362,
    0.0617423573078617,
    0.677091334714969,
    0.261166307977169,
    0.0676299003113212,
    0.776391640116387,
    0.155978459572292,
    0.0744920433909648,
    0.839435632097658,
    0.0860723245113772,
    0.0861773378606726,
    0.868949476882192,
    0.0448731852571353,
    0.111426606563037,
    0.866285680464867,
    0.0222877129720966,
    0.168533883258451,
    0.821085255316623,
    0.0103808614249255,
    0.288999088189684,
    0.706734753700359,
    0.00426615810995705,
    0.499999831382399,
    0.498701228195514,
    0.00129894042208719,
    138.218261123987,
    138.142448455264,
    138.004004756574,
    137.752569082519,
    137.30008896966,
    136.497706867856,
    135.105869756338,
    132.761818484263,
    128.946300378709,
    122.974537906055,
    119.603931603337,
    115.962772323551,
    112.74209986058,
    110.347188045033,
    108.70954501319,
    107.441697569723,
    105.957831611123,
    103.419117063284,
    98.8334280645033,
    92.0788402026633,
    290.693679849678,
    290.657819519347,
    290.594232438907,
    290.484456126492,
    290.303104987629,
    290.023470685651,
    289.63303431905,
    289.157768338486,
    288.756433344086,
    288.483154872712,
    291.408466086457,
    295.179074523904,
    298.905296864918,
    301.799152666621,
    303.639887827129,
    304.612731102186,
    305.095052123396,
    306.009780640969,
    309.615497293676,
]

solution_x_hydcar6 = [
    0.00547224855247539,
    0.129537223328971,
    0.864990528118553,
    0.0200767183669765,
    0.222555601643247,
    0.757367679989776,
    0.0645143011929696,
    0.330253432947576,
    0.605232265859455,
    0.11720095026151,
    0.442832683163582,
    0.439966366574908,
    0.249447001505967,
    0.501567512749221,
    0.248985485744812,
    0.49635183429835,
    0.41364185111402,
    0.0900063145876308,
    132.682545958191,
    127.942279488574,
    120.569346006351,
    113.649736051609,
    103.977001731533,
    93.190167360106,
    288.901721907574,
    288.557797979748,
    288.669020253238,
    293.338510559527,
    303.020843068825,
]

solution_x_chandheq = [
    1.03193763982731,
    1.05959255334421,
    1.08526594952621,
    1.10970100935346,
    1.13325846509222,
    1.1561488520675,
    1.17850891776157,
    1.20043395037072,
    1.22199374286983,
    1.24324135545807,
    1.26421831174173,
    1.28495786789176,
    1.30548716797879,
    1.32582872000509,
    1.34600143906308,
    1.36602140438713,
    1.38590242136331,
    1.40565644700147,
    1.42529391759945,
    1.444824004916,
    1.46425481914852,
    1.48359357169703,
    1.50284670709285,
    1.52202001097839,
    1.54111869927001,
    1.56014749237892,
    1.57911067745231,
    1.5980121609242,
    1.6168555131638,
    1.63564400663052,
    1.65438064865624,
    1.67306820975295,
    1.6917092481714,
    1.71030613130062,
    1.72886105439144,
    1.74737605700204,
    1.76585303749503,
    1.78429376586088,
    1.80269989509754,
    1.82107297133978,
    1.83941444290175,
    1.8577256683716,
    1.87600792387643,
    1.89426240961895,
    1.91249025577257,
    1.93069252781019,
    1.94887023133117,
    1.96702431644297,
    1.98515568174637,
    2.00326517796676,
    2.02135361126925,
    2.03942174629013,
    2.05747030891362,
    2.07549998881954,
    2.09351144182413,
    2.11150529203427,
    2.12948213383265,
    2.14744253370965,
    2.16538703195621,
    2.18331614422997,
    2.20123036300614,
    2.21913015892323,
    2.23701598203249,
    2.25488826295945,
    2.27274741398485,
    2.2905938300516,
    2.30842788970374,
    2.32624995596294,
    2.34406037714746,
    2.36185948763803,
    2.37964760859467,
    2.39742504862837,
    2.41519210443085,
    2.43294906136546,
    2.4506961940223,
    2.46843376673989,
    2.4861620340959,
    2.50388124136907,
    2.5215916249744,
    2.53929341287334,
    2.55698682496081,
    2.5746720734304,
    2.59234936311949,
    2.61001889183534,
    2.62768085066354,
    2.64533542425988,
    2.66298279112679,
    2.68062312387517,
    2.69825658947265,
    2.71588334947907,
    2.73350356026996,
    2.75111737324872,
    2.76872493504819,
    2.78632638772231,
    2.8039218689283,
    2.82151151210005,
    2.83909544661315,
    2.85667379794206,
    2.87424668780986,
    2.89181423433096,
]

solution_x_drcavty1 = [
    -0.00213032215682564,
    -0.00632160985219625,
    -0.0105012245122517,
    -0.0130336191058597,
    -0.0132900914400903,
    -0.0114792332679269,
    -0.00839144224158116,
    -0.0051035242863943,
    -0.00247950009566121,
    -0.000809803857375086,
    -0.00648082333692072,
    -0.0165939249892455,
    -0.0256022249630023,
    -0.0309647177000335,
    -0.0319502379980782,
    -0.0288416260504077,
    -0.0226535603464244,
    -0.0151205132591194,
    -0.00822521191451112,
    -0.00315693957774516,
    -0.013943274719417,
    -0.0309322486086521,
    -0.0439915899865283,
    -0.0511196933149416,
    -0.0522682735036741,
    -0.0479415945437664,
    -0.0390952061165977,
    -0.0275753143316577,
    -0.0160888343974606,
    -0.00671104728404122,
    -0.0238692672664986,
    -0.0459811685454422,
    -0.0606963348435154,
    -0.0681899614364762,
    -0.069245027176538,
    -0.0642643377146763,
    -0.0537886074108685,
    -0.0392209005716418,
    -0.0236068520361314,
    -0.010151272546492,
    -0.0341845113104038,
    -0.0577410136205669,
    -0.0720308594708384,
    -0.0791724289400301,
    -0.0802090740122963,
    -0.0751617996441493,
    -0.0642894613736943,
    -0.0485716722871528,
    -0.0305572535104929,
    -0.0135769476006721,
    -0.0432821995805627,
    -0.0648483720916718,
    -0.0780319031329218,
    -0.0845698172436877,
    -0.0854857808039839,
    -0.0802394989010772,
    -0.0687196435937994,
    -0.0519419634937786,
    -0.0325864160482548,
    -0.0142770170052294,
    -0.050624031514312,
    -0.0676496934329722,
    -0.0796350982279252,
    -0.0850409891630742,
    -0.0857554671733092,
    -0.081017599095544,
    -0.0705052946842552,
    -0.0546875754310494,
    -0.0354801994881535,
    -0.015848766222106,
    -0.0560193908040228,
    -0.0666234054686394,
    -0.0770851991823725,
    -0.0802259108413924,
    -0.0796396589250139,
    -0.073680414881395,
    -0.0628471172277767,
    -0.0476440179910058,
    -0.0298667483820774,
    -0.0124984383624467,
    -0.0588545900814349,
    -0.0620617289038392,
    -0.0702247969504254,
    -0.0710576997080618,
    -0.0711744295075785,
    -0.0666450030684635,
    -0.058921213310757,
    -0.047596207121411,
    -0.0333614632811867,
    -0.0169820689488235,
    -0.0566451462933706,
    -0.0539278421894556,
    -0.0569531054132673,
    -0.0527462831268673,
    -0.0502646332273749,
    -0.0442541626387378,
    -0.0376039589209412,
    -0.0289005490071553,
    -0.0192796575190375,
    -0.00940428117787546,
]

solution_x_methane = [
    107.7653795798063,
    0.09225723236421929,
    0.9077427676357807,
    102.68498908598441,
    0.1821995285312063,
    0.8178004714687936,
    97.71772476055263,
    0.28421889854366617,
    0.7157811014563338,
    96.57726115013135,
    0.30530731675985745,
    0.6946926832401424,
    94.26309926727772,
    0.3566490103973165,
    0.6433509896026832,
    89.98899748591788,
    0.46779111102816195,
    0.5322088889718375,
    83.97342066984532,
    0.6573895966863115,
    0.34261040331368847,
    78.32157508655418,
    0.8759450903481356,
    0.12405490965186436,
    886.7137742582912,
    910.3656929177117,
    922.1591291059583,
    926.0766775727482,
    935.1735260591255,
    952.4236258294623,
    975.0192103423753,
]


def _problem(
    function: BenchmarkFunction,
    start_x: list[float],
    solution_x: list[float] | None,
    solution_fun: float,
    bounds: Bounds | None = None,
) -> BenchmarkProblem:
    """Create a benchmark problem from the information in the problem table.

    Args:
        function: The least-squares benchmark function.
        start_x: The start parameters.
        solution_x: The parameters at the solution or None if they are not unique.
        solution_fun: The sum of squared residuals at the solution.
        bounds: The bounds of the original problem. They are stored in the info of the
            problem but, as in all previous versions, not passed to the optimizers.

    Returns:
        The benchmark problem. The solution is marked as exact if solution_fun is zero
        because a sum of squares cannot be smaller. All other solutions are the best
        known values.

    """
    solution_params = None
    if solution_x is not None:
        solution_params = np.array(solution_x, dtype=np.float64)

    return BenchmarkProblem(
        function=function,
        start_params=np.array(start_x, dtype=np.float64),
        solution=BenchmarkSolution(
            fun=float(solution_fun), params=solution_params, exact=solution_fun == 0
        ),
        info={} if bounds is None else {"bounds": bounds},
    )


CARTIS_ROBERTS_PROBLEMS: dict[str, BenchmarkProblem] = {
    "arglale": _problem(
        # arglale is the same as linear_full_rank with specific settings
        function=LinearFullRank(dim_out=400),
        start_x=[1] * 100,
        solution_x=[-0.99999952] * 100,
        solution_fun=300,
    ),
    "arglble": _problem(
        # arglble is the same as linear_rank_one with specific settings
        function=LinearRankOne(dim_out=400),
        start_x=[1] * 100,
        solution_x=None,  # multiple argmins
        solution_fun=99.62547,
    ),
    "argtrig": _problem(
        function=Argtrig(),
        start_x=[1 / 100] * 100,
        solution_x=[0] * 100,
        solution_fun=0,
    ),
    "artif": _problem(
        function=Artif(),
        start_x=[1] * 100,
        solution_x=None,
        solution_fun=0,
    ),
    "arwhdne": _problem(
        function=Arwhdne(),
        start_x=[1] * 100,
        solution_x=[0.706011] * 99 + [0],
        solution_fun=27.66203,
    ),
    "bdvalues": _problem(
        function=Bdvalues(),
        start_x=get_start_points_bdvalues(100, 1000),
        solution_x=solution_x_bdvalues,
        solution_fun=0,
    ),
    "bratu_2d": _problem(
        function=Bratu2d(alpha=4),
        start_x=[0] * 64,
        solution_x=solution_x_bratu_2d,
        solution_fun=0,
    ),
    "bratu_2d_t": _problem(
        function=Bratu2d(alpha=6.80812),
        start_x=[0] * 64,
        solution_x=solution_x_bratu_2d_t,
        solution_fun=1.8534736e-05,
    ),
    "bratu_3d": _problem(
        function=Bratu3d(alpha=6.80812),
        start_x=[0] * 27,
        solution_x=solution_x_bratu_3d,
        solution_fun=0,
    ),
    "brownale": _problem(
        function=BrownAlmostLinear(),
        start_x=[0.5] * 100,
        solution_x=[1] * 100,
        solution_fun=0,
    ),
    "broydn_3d": _problem(
        function=Broydn3d(),
        start_x=[-1] * 100,
        solution_x=solution_x_broydn_3d,
        solution_fun=0,
    ),
    "cbratu_2d": _problem(
        function=Cbratu2d(),
        start_x=[0] * (2 * 5 * 5),
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "broydn_bd": _problem(
        function=BroydnBd(),
        start_x=[1] * 100,
        solution_x=solution_x_broydn_bd,
        solution_fun=0,
    ),
    "chandheq": _problem(
        function=Chandheq(),
        start_x=[1] * 100,
        solution_x=solution_x_chandheq,
        solution_fun=0,
        bounds=Bounds(lower=np.zeros(100)),
    ),
    "chemrcta": _problem(
        function=Chemrcta(),
        start_x=[1] * 100,
        solution_x=None,
        solution_fun=0,
        bounds=Bounds(lower=np.concatenate([np.zeros(50), 1e-7 * np.ones(50)])),
    ),
    "chemrctb": _problem(
        function=Chemrctb(),
        start_x=[1] * 100,
        # With equal parameters, all residuals except the first are zero up to a term of
        # about 1e-215. The first one is zero if the parameters are 5 / 104.
        solution_x=[5 / 104] * 100,
        # According to table 3 in Cartis and Roberts (2019), the minimum is at
        # 1.404424e-3. This is a local minimum.
        solution_fun=0,
        bounds=Bounds(lower=1e-7 * np.ones(100)),
    ),
    "chnrsbne": _problem(
        function=Chnrsbne(),
        start_x=[-1] * 50,
        solution_x=[1] * 50,
        solution_fun=0,
    ),
    "drcavty1": _problem(
        function=Drcavty(r=500),
        start_x=[0] * 100,
        solution_x=solution_x_drcavty1,
        solution_fun=0,
    ),
    "drcavty2": _problem(
        function=Drcavty(r=1000),
        start_x=[0] * 100,
        solution_x=None,  # multiple argmins
        # According to table 3 in Cartis and Roberts (2019), the minimum is at
        # 5.449602e-3. This is a local minimum.
        solution_fun=0,
    ),
    "drcavty3": _problem(
        function=Drcavty(r=4500),
        start_x=[0] * 100,
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "eigena": _problem(
        function=Eigen(matrix=np.diag(np.arange(1.0, 11.0))),
        start_x=[1] * 10 + np.eye(10).flatten().tolist(),
        solution_x=[*np.arange(1, 11).tolist(), 1] + ([0] * 10 + [1]) * 9,
        solution_fun=0,
        bounds=Bounds(lower=np.zeros(110)),
    ),
    "eigenb": _problem(
        function=Eigen(matrix=_create_tridiagonal_matrix(-1, 2, -1, dim=10)),
        start_x=[1] * 10 + np.eye(10).flatten().tolist(),
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "flosp2hh": _problem(
        function=Flosp2(a=(1, 0, -1), b=(1, 0, -1), ra=1e7),
        start_x=[0] * 59,
        solution_x=None,  # multiple argmins
        solution_fun=1 / 3,
    ),
    "flosp2hl": _problem(
        function=Flosp2(a=(1, 0, -1), b=(1, 0, -1), ra=1e3),
        start_x=[0] * 59,
        solution_x=None,  # multiple argmins
        solution_fun=1 / 3,
    ),
    "flosp2hm": _problem(
        function=Flosp2(a=(1, 0, -1), b=(1, 0, -1), ra=1e5),
        start_x=[0] * 59,
        solution_x=None,  # multiple argmins
        solution_fun=1 / 3,
    ),
    "flosp2th": _problem(
        function=Flosp2(a=(0, 1, 0), b=(0, 1, 1), ra=1e7),
        start_x=[0] * 59,
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "flosp2tl": _problem(
        function=Flosp2(a=(0, 1, 0), b=(0, 1, 1), ra=1e3),
        start_x=[0] * 59,
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "flosp2tm": _problem(
        function=Flosp2(a=(0, 1, 0), b=(0, 1, 1), ra=1e5),
        start_x=[0] * 59,
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "freurone": _problem(
        function=Freurone(),
        start_x=[0.5, -2] + [0] * 98,
        solution_x=solution_x_freurone,
        # According to table 3 in Cartis and Roberts (2019), the minimum is at
        # 1.196458e4. This is a local minimum.
        solution_fun=137.6462431446852,
    ),
    "hatfldg": _problem(
        function=Hatfldg(),
        start_x=[1] * 25,
        solution_x=[0] * 11 + [-1, 1] + [0] * 12,
        solution_fun=0,
    ),
    "hydcar20": _problem(
        function=Hydcar(n=20, m=3, k=9),
        start_x=get_start_points_hydcar20(),
        solution_x=solution_x_hydcar20,
        solution_fun=0,
    ),
    "hydcar6": _problem(
        function=Hydcar(n=6, m=3, k=2),
        start_x=get_start_points_hydcar6(),
        solution_x=solution_x_hydcar6,
        solution_fun=0,
    ),
    "integreq": _problem(
        function=Integreq(),
        start_x=(np.arange(1, 101) / 101 * (np.arange(1, 101) / 101 - 1)).tolist(),
        solution_x=solution_x_integreq,
        solution_fun=0,
    ),
    "luksan11": _problem(
        function=Luksan11(),
        start_x=[-0.8] * 100,
        solution_x=[1] * 100,
        solution_fun=0,
    ),
    "luksan12": _problem(
        function=Luksan12(),
        start_x=[-1] * 98,
        solution_x=solution_x_luksan12,
        # According to table 3 in Cartis and Roberts (2019), the minimum is at 4292.197.
        # This is a local minimum.
        solution_fun=1646.6864929207388,
    ),
    "luksan13": _problem(
        function=Luksan13(),
        start_x=[-1] * 98,
        solution_x=solution_x_luksan13,
        solution_fun=25188.859589645166,
    ),
    "luksan14": _problem(
        function=Luksan14(),
        start_x=[-1] * 98,
        solution_x=solution_x_luksan14,
        solution_fun=123.9235,
    ),
    "luksan15": _problem(
        function=Luksan15(),
        start_x=[-0.8, 1.2, -1.2, 0.8] * 25,
        solution_x=solution_x_luksan15,
        solution_fun=3.569697,
    ),
    "luksan16": _problem(
        function=Luksan16(),
        start_x=[-0.8, 1.2, -1.2, 0.8] * 25,
        solution_x=None,  # multiple argmins
        solution_fun=3.569697,
    ),
    "luksan17": _problem(
        function=Luksan17(),
        start_x=[-0.8, 1.2, -1.2, 0.8] * 25,
        solution_x=None,  # multiple argmins
        solution_fun=0.4931613,
    ),
    "luksan21": _problem(
        function=Luksan21(),
        start_x=[ih * (ih - 1) for ih in np.arange(1, 101) * (1 / 101)],
        solution_x=solution_x_luksan21,
        solution_fun=0,
    ),
    "luksan22": _problem(
        function=Luksan22(),
        start_x=[-1.2 if i % 2 == 0 else 1 for i in range(100)],
        solution_x=solution_x_luksan22,
        # The function has lower values if the last parameters are very large and each
        # of them is the square of the previous one, but no minimum was found there. In
        # Cartis and Roberts (2019), the minimum is at 872.9230 because the last
        # parameter is missing in the last residual.
        solution_fun=873.9145987353877,
    ),
    "methanb8": _problem(
        function=Methane(),
        start_x=get_start_points_methanb8(),
        solution_x=solution_x_methane,
        solution_fun=0,
    ),
    "methanl8": _problem(
        function=Methane(),
        start_x=get_start_points_methanl8(),
        solution_x=solution_x_methane,
        solution_fun=0,
    ),
    "morebvne": _problem(
        function=Morebvne(),
        start_x=[t * (t - 1) for t in np.arange(1, 101) * (1 / 101)],
        solution_x=solution_x_morebvne,
        solution_fun=0,
    ),
    "msqrta": _problem(
        function=Msqrta(
            matrix=np.linalg.matrix_power(get_solution_msqrta(10), 2),
        ),
        start_x=get_start_points_msqrta(10),
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "msqrtb": _problem(
        function=Msqrta(
            matrix=np.linalg.matrix_power(get_solution_msqrta(10, flag=2), 2),
        ),
        start_x=get_start_points_msqrta(10, flag=2),
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "oscigrne": _problem(
        function=Oscigrne(),
        start_x=[-2] + [1] * 99,
        solution_x=[1] * 100,
        solution_fun=0,
    ),
    "penalty_1": _problem(
        function=Penalty1(),
        start_x=list(range(1, 101)),
        solution_x=[0.050009497198953055] * 100,
        # In Cartis and Roberts (2019), the minimum is at 9.025e-9 because the CUTEst
        # problem PENLT1NE uses a factor of 1e-5 instead of its square root.
        solution_fun=0.0009024909768042963,
    ),
    "penalty_2": _problem(
        function=Penalty2(),
        start_x=[0.5] * 100,
        solution_x=solution_x_penalty2,
        solution_fun=0.9809377,
    ),
    "powellse": _problem(
        function=ExtendedPowellSingular(),
        start_x=[3.0, -1.0, 0.0, 1] * 25,
        solution_x=[0] * 100,
        solution_fun=0,
    ),
    "qr3d": _problem(
        function=Qr3d(m=5),
        start_x=get_start_points_qr3d(5),
        solution_x=solution_x_qr3d,
        solution_fun=0,
        bounds=Bounds(
            lower=np.concatenate(
                [
                    np.full(25, -np.inf),
                    np.where(np.equal(*np.triu_indices(5)), 0, -np.inf),
                ]
            )
        ),
    ),
    "qr3dbd": _problem(
        function=Qr3dbd(),
        start_x=get_start_points_qr3dbd(5),
        solution_x=solution_x_qr3dbd,
        solution_fun=0,
        bounds=Bounds(
            lower=np.concatenate(
                [
                    np.full(25, -np.inf),
                    np.where(np.equal(*_get_qr3dbd_positions()), 0, -np.inf),
                ]
            )
        ),
    ),
    "spmsqrt": _problem(
        function=Spmsqrt(),
        start_x=get_start_points_spmsqrt(34),
        solution_x=solution_x_spmsqrt,
        solution_fun=0,
    ),
    "semicn2u": _problem(
        function=Semicon2(),
        start_x=[0] * 100,
        solution_x=solution_x_semicon2,
        solution_fun=0,
    ),
    "semicon2": _problem(
        function=Semicon2(),
        start_x=[0] * 100,
        solution_x=solution_x_semicon2,
        solution_fun=0,
        bounds=Bounds(lower=-5 * np.ones(100), upper=(0.2 * 700 + 5) * np.ones(100)),
    ),
    "vardimne": _problem(
        function=Vardimne(),
        start_x=[1 - i / 100 for i in range(1, 101)],
        solution_x=[1] * 100,
        solution_fun=0,
    ),
    "watsonne": _problem(
        function=Watson(),
        start_x=[0] * 31,
        solution_x=solution_x_watson,
        solution_fun=0,
    ),
    "yatpsq_1": _problem(
        function=Yatpsq1(dim_in=10),
        start_x=[6] * 100 + [0] * 20,
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
    "yatpsq_2": _problem(
        function=Yatpsq2(dim_in=10),
        start_x=[10] * 100 + [0] * 20,
        solution_x=None,  # multiple argmins
        solution_fun=0,
    ),
}
