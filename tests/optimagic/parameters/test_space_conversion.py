import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae
from numpy.testing import assert_array_equal

from optimagic import first_derivative
from optimagic.parameters.space_conversion import (
    InternalParams,
    _multiply_from_left,
    _multiply_from_right,
    get_space_converter,
)
from optimagic.utilities import get_rng


def _get_test_case_no_constraint():
    n_params = 10
    fp = InternalParams(
        values=np.arange(n_params),
        lower_bounds=np.full(n_params, -1),
        upper_bounds=np.full(n_params, 11),
        names=list("abcdefghij"),
    )

    constraints = []
    return constraints, fp, fp


def _get_test_case_fixed(with_value):
    fp = InternalParams(
        values=np.arange(5),
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.full(5, np.inf),
        names=list("abcde"),
    )
    if with_value:
        constraints = [{"index": [0, 2, 4], "type": "fixed", "value": [0, 2, 4]}]
    else:
        constraints = [{"index": [0, 2, 4], "type": "fixed"}]

    internal = InternalParams(
        values=np.array([1, 3]),
        lower_bounds=np.full(2, -np.inf),
        upper_bounds=np.full(2, np.inf),
        names=None,
    )

    return constraints, fp, internal


def _get_test_case_increasing(as_one):
    fp = InternalParams(
        values=np.array([0.1, 2.2, 2.3, 10.1, -1]),
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.full(5, np.inf),
        names=list("abcde"),
    )

    internal = InternalParams(
        values=np.array([0.1, -2.1, -0.1, -7.8, -1]),
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.array([np.inf, 0, 0, 0, np.inf]),
        names=None,
    )

    if as_one:
        constraints = [{"type": "increasing", "index": [0, 1, 2, 3]}]
    else:
        constraints = [
            {"type": "increasing", "index": [0, 1, 2]},
            {"type": "increasing", "index": [2, 3]},
        ]

    return constraints, fp, internal


def _get_test_case_decreasing(as_one):
    fp = InternalParams(
        values=np.array([0.1, 2.2, 2.3, 10.1, -1]),
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.full(5, np.inf),
        names=list("abcde"),
    )

    internal = InternalParams(
        values=np.array([0.1, -2.1, -0.1, -7.8, -1]),
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.array([np.inf, 0, 0, 0, np.inf]),
        names=None,
    )

    if as_one:
        constraints = [{"type": "decreasing", "index": [3, 2, 1, 0]}]
    else:
        constraints = [
            {"type": "decreasing", "index": [2, 1, 0]},
            {"type": "decreasing", "index": [3, 2]},
        ]

    return constraints, fp, internal


def _get_test_case_equality(as_one):
    fp = InternalParams(
        values=np.array([0, 1.5, 1.5, 0, 1.5, 1]),
        lower_bounds=np.array([-10, 1, 0.9, -np.inf, -np.inf, -10]),
        upper_bounds=np.full(6, np.inf),
        names=list("abcdef"),
    )

    internal = InternalParams(
        values=np.array([0, 1.5, 0, 1]),
        lower_bounds=np.array([-10, 1, -np.inf, -10]),
        upper_bounds=np.full(4, np.inf),
        names=None,
    )

    if as_one:
        constraints = [{"type": "equality", "index": [1, 2, 4]}]
    else:
        constraints = [
            {"type": "equality", "index": [1, 2]},
            {"type": "equality", "index": [1, 4]},
        ]

    return constraints, fp, internal


def _get_test_case_probability():
    fp = InternalParams(
        values=np.array([0.1, 0.2, 0.2, 0.5, 10]),
        lower_bounds=np.full(5, -np.inf),
        upper_bounds=np.full(5, np.inf),
        names=list("abcde"),
    )

    internal = InternalParams(
        values=np.array([0.2, 0.4, 0.4, 10]),
        lower_bounds=np.array([0, 0, 0, -np.inf]),
        upper_bounds=np.full(4, np.inf),
        names=None,
    )

    constraints = [{"type": "probability", "index": [0, 1, 2, 3]}]

    return constraints, fp, internal


def _get_test_case_uncorrelated_covariance():
    fp = InternalParams(
        values=np.array([1, 0, 4, 0, 0, 9, 10]),
        lower_bounds=np.full(7, -np.inf),
        upper_bounds=np.full(7, np.inf),
        names=list("abcdefg"),
    )

    internal = InternalParams(
        values=np.array([1, 4, 9, 10]),
        lower_bounds=np.array([0, 0, 0, -np.inf]),
        upper_bounds=np.full(4, np.inf),
        names=None,
    )

    constraints = [
        {"type": "covariance", "index": [0, 1, 2, 3, 4, 5]},
        {"type": "fixed", "index": [1, 3, 4], "value": 0},
    ]

    return constraints, fp, internal


def _get_test_case_covariance():
    fp = InternalParams(
        values=np.array([1, -0.2, 1.2, -0.2, 0.1, 1.3, 0.1, -0.05, 0.2, 1, 10]),
        lower_bounds=np.full(11, -np.inf),
        upper_bounds=np.full(11, np.inf),
        names=list("abcdefghijk"),
    )

    internal = InternalParams(
        values=np.array(
            [
                1,
                -0.2,
                1.07703296,
                -0.2,
                0.0557086,
                1.12111398,
                0.1,
                -0.0278543,
                0.19761748,
                0.97476739,
                10,
            ]
        ),
        lower_bounds=np.array(
            [0, -np.inf, 0, -np.inf, -np.inf, 0, -np.inf, -np.inf, -np.inf, 0, -np.inf]
        ),
        upper_bounds=np.full(11, np.inf),
        names=None,
    )

    constraints = [{"type": "covariance", "index": np.arange(10)}]

    return constraints, fp, internal


def _get_test_case_normalized_covariance():
    fp = InternalParams(
        values=np.array([4, 0.1, 2, 0.2, 0.3, 3, 10]),
        lower_bounds=np.full(7, -np.inf),
        upper_bounds=np.full(7, np.inf),
        names=list("abcdefg"),
    )

    internal = InternalParams(
        values=np.array([0.05, 1.4133294025, 0.1, 0.2087269956, 1.7165177078, 10]),
        lower_bounds=[-np.inf, 0, -np.inf, -np.inf, 0, -np.inf],  # ty:ignore[invalid-argument-type]
        upper_bounds=np.full(6, np.inf),
        names=None,
    )

    constraints = [
        {"type": "covariance", "index": np.arange(6)},
        {"type": "fixed", "index": [0], "value": 4},
    ]

    return constraints, fp, internal


def _get_test_case_sdcorr():
    fp = InternalParams(
        values=np.array([2, 1.5, 3, 0.2, 0.15, 0.33, 10]),
        lower_bounds=np.full(7, -np.inf),
        upper_bounds=np.full(7, np.inf),
        names=list("abcdefg"),
    )

    internal = InternalParams(
        values=np.array([2, 0.3, 1.46969385, 0.45, 0.91855865, 2.82023935, 10]),
        lower_bounds=np.array([0, -np.inf, 0, -np.inf, -np.inf, 0, -np.inf]),
        upper_bounds=np.full(7, np.inf),
        names=None,
    )

    constraints = [{"type": "sdcorr", "index": np.arange(6)}]

    return constraints, fp, internal


TEST_CASES = {
    "no_constraints": _get_test_case_no_constraint(),
    "fixed_at_start": _get_test_case_fixed(with_value=False),
    "fixed_at_value": _get_test_case_fixed(with_value=True),
    "one_increasing": _get_test_case_increasing(as_one=True),
    "overlapping_increasing": _get_test_case_increasing(as_one=False),
    "one_decreasing": _get_test_case_decreasing(as_one=True),
    "overlapping_decreasing": _get_test_case_decreasing(as_one=False),
    "one_equality": _get_test_case_equality(as_one=True),
    "everlapping_equality": _get_test_case_equality(as_one=False),
    "probability": _get_test_case_probability(),
    "uncorrelated_covariance": _get_test_case_uncorrelated_covariance(),
    "covariance": _get_test_case_covariance(),
    "normalized_covariance": _get_test_case_normalized_covariance(),
    "sdcorr": _get_test_case_sdcorr(),
}


PARAMETRIZATION = list(TEST_CASES.values())
IDS = list(TEST_CASES)


@pytest.mark.parametrize(
    "constraints, params, expected_internal", PARAMETRIZATION, ids=IDS
)
def test_space_converter_with_params(constraints, params, expected_internal):
    converter, internal = get_space_converter(
        internal_params=params,
        internal_constraints=constraints,
    )

    aaae(internal.values, expected_internal.values)
    aaae(internal.lower_bounds, expected_internal.lower_bounds)
    aaae(internal.upper_bounds, expected_internal.upper_bounds)

    aaae(converter.params_to_internal(params.values), expected_internal.values)
    aaae(converter.params_from_internal(expected_internal.values), params.values)

    numerical_jacobian = first_derivative(
        converter.params_from_internal, expected_internal.values
    ).derivative

    calculated_jacobian = converter.derivative_to_internal(
        external_derivative=np.eye(len(params.values)),
        internal_values=expected_internal.values,
    )

    aaae(calculated_jacobian, numerical_jacobian)


def _get_nonlinear_criterion(n_params):
    """Get a criterion function whose derivatives depend on all parameters."""
    rng = get_rng(1234)
    weights = rng.uniform(size=n_params)
    raw = rng.uniform(size=(n_params, n_params))
    matrix = raw + raw.T

    def gradient(x):
        return weights * x**2 + matrix @ x

    def hessian(x):
        return np.diag(2 * weights * x) + matrix

    return gradient, hessian


@pytest.mark.parametrize("gradient_type", ["external", "internal"])
@pytest.mark.parametrize(
    "constraints, params, expected_internal", PARAMETRIZATION, ids=IDS
)
def test_space_converter_with_second_derivatives(
    constraints, params, expected_internal, gradient_type
):
    converter, internal = get_space_converter(
        internal_params=params,
        internal_constraints=constraints,
    )
    gradient, hessian = _get_nonlinear_criterion(len(params.values))
    x = internal.values
    external = converter.params_from_internal(x)

    def internal_gradient(x):
        return converter.derivative_to_internal(
            gradient(converter.params_from_internal(x)), x
        )

    expected = np.atleast_2d(first_derivative(internal_gradient, x).derivative)

    if gradient_type == "external":
        linearization = converter.linearize(
            x, external_gradient=gradient(external), internal_gradient=None
        )
    else:
        linearization = converter.linearize(
            x, external_gradient=None, internal_gradient=internal_gradient(x)
        )

    aaae(linearization.hessian_to_internal(hessian(external)), expected, decimal=5)

    direction = get_rng(0).normal(size=len(x))
    external_direction = linearization.direction_from_internal(direction)
    product = linearization.hessian_product_to_internal(
        hessian(external) @ external_direction, direction
    )
    aaae(product, expected @ direction, decimal=5)


def test_linearize_without_gradient_raises_error_for_nonlinear_transformations():
    constraints, params, expected_internal = TEST_CASES["probability"]
    converter, _ = get_space_converter(
        internal_params=params, internal_constraints=constraints
    )
    assert converter.has_nonlinear_transformations
    with pytest.raises(ValueError, match="needs a gradient"):
        converter.linearize(expected_internal.values, external_gradient=None)


@pytest.mark.parametrize(
    "name", ["no_constraints", "fixed_at_start", "one_increasing", "one_equality"]
)
def test_linearize_does_not_need_gradient_for_linear_transformations(name):
    constraints, params, expected_internal = TEST_CASES[name]
    converter, _ = get_space_converter(
        internal_params=params, internal_constraints=constraints
    )
    assert not converter.has_nonlinear_transformations
    linearization = converter.linearize(
        expected_internal.values, external_gradient=None
    )
    assert linearization.curvature is None
    assert (linearization.jacobian is None) == (name == "no_constraints")


@pytest.mark.parametrize("seed", range(5))
def test_multiply_from_left_and_right(seed):
    rng = get_rng(seed)
    mat_list = [rng.uniform(size=(10, 10)) for i in range(5)]
    a, b, c, d, e = mat_list

    expected = a @ b @ c @ d @ e

    calc_from_left = _multiply_from_left(mat_list)
    calc_from_right = _multiply_from_right(mat_list)

    aaae(calc_from_left, expected)
    aaae(calc_from_right, expected)


# ======================================================================================
# Derivatives with respect to fixed parameters must not influence the internal
# derivative.
# ======================================================================================

# name: (constraints, external values, positions of fixed params)
FIXED_PARAMS_CASES = {
    "fixed": (
        [{"index": [0, 2], "type": "fixed"}],
        np.array([1.0, 2.0, 3.0, 4.0]),
        [0, 2],
    ),
    "fixed_and_increasing": (
        [{"index": [0], "type": "fixed"}, {"index": [1, 2, 3], "type": "increasing"}],
        np.array([5.0, 1.0, 2.0, 3.0]),
        [0],
    ),
    "fixed_and_probability": (
        [
            {"index": [4], "type": "fixed"},
            {"index": [0, 1, 2, 3], "type": "probability"},
        ],
        np.array([0.1, 0.2, 0.2, 0.5, 10.0]),
        [4],
    ),
    "fixed_and_equality": (
        [{"index": [1], "type": "fixed"}, {"index": [1, 2], "type": "equality"}],
        np.array([0.0, 1.5, 1.5, 3.0]),
        [1, 2],
    ),
    "fixed_inside_probability": (
        [
            {"index": [0], "type": "fixed"},
            {"index": [0, 1, 2, 3], "type": "probability"},
        ],
        np.array([0.1, 0.2, 0.2, 0.5]),
        [0],
    ),
    "fixed_inside_covariance": (
        [
            {"index": [0], "type": "fixed"},
            {"index": [0, 1, 2, 3, 4, 5], "type": "covariance"},
        ],
        np.array([1.0, 0.1, 2.0, 0.2, 0.3, 3.0]),
        [0],
    ),
    "fixed_inside_sdcorr": (
        [
            {"index": [0], "type": "fixed"},
            {"index": [0, 1, 2, 3, 4, 5], "type": "sdcorr"},
        ],
        np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]),
        [0],
    ),
    "equal_to_fixed_inside_covariance": (
        [
            {"index": [0], "type": "fixed"},
            {"index": [0, 1, 2], "type": "covariance"},
            {"index": [0, 3], "type": "equality"},
        ],
        np.array([1.0, 0.1, 2.0, 1.0]),
        [0, 3],
    ),
}


def _get_converter_and_internal_values(constraints, values):
    params = InternalParams(
        values=values,
        lower_bounds=np.full(len(values), -np.inf),
        upper_bounds=np.full(len(values), np.inf),
        names=[str(i) for i in range(len(values))],
    )
    converter, internal = get_space_converter(
        internal_params=params, internal_constraints=constraints
    )
    return converter, internal.values


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("n_rows", [None, 2, 8], ids=["gradient", "wide", "tall"])
@pytest.mark.parametrize(
    "constraints, values, fixed",
    list(FIXED_PARAMS_CASES.values()),
    ids=list(FIXED_PARAMS_CASES),
)
def test_derivative_to_internal_ignores_fixed_params(
    constraints, values, fixed, n_rows, invalid
):
    converter, internal_values = _get_converter_and_internal_values(constraints, values)

    shape = (len(values),) if n_rows is None else (n_rows, len(values))
    valid_derivative = get_rng(0).uniform(size=shape)
    invalid_derivative = valid_derivative.copy()
    invalid_derivative[..., fixed] = invalid
    passed_derivative = invalid_derivative.copy()

    expected = converter.derivative_to_internal(valid_derivative, internal_values)
    got = converter.derivative_to_internal(passed_derivative, internal_values)

    assert np.isfinite(got).all()
    aaae(got, expected)
    # the derivative that was passed in is not modified
    assert_array_equal(passed_derivative, invalid_derivative)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("n_rows", [None, 2, 8], ids=["gradient", "wide", "tall"])
@pytest.mark.parametrize(
    "constraints, values, fixed",
    list(FIXED_PARAMS_CASES.values()),
    ids=list(FIXED_PARAMS_CASES),
)
def test_derivative_to_internal_keeps_invalid_values_of_other_params(
    constraints, values, fixed, n_rows, invalid
):
    converter, internal_values = _get_converter_and_internal_values(constraints, values)

    shape = (len(values),) if n_rows is None else (n_rows, len(values))
    for position in set(range(len(values))) - set(fixed):
        derivative = get_rng(0).uniform(size=shape)
        derivative[..., position] = invalid

        got = converter.derivative_to_internal(derivative, internal_values)

        assert not np.isfinite(got).all()
