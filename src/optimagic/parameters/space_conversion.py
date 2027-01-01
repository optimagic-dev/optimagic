"""Handle constraints by reparametrizations.

The functions in this module allow to convert between internal and external parameter
vectors.

An external parameter vector is a possibly flattened version of the parameter vector as
it was specified by the user. This external parameter vector might be subject to
constraints, such as the condition that the first two parameters are equal.

An internal parameter vector is an internal representation of the parameters in a
different space. The internal parameters are meaningless and have no direct
interpretation. However, the internal parameter vector has two important properties:
1. It is only subject to box constraints
2. `reparametrize_from_internal(internal_parameter)` always produces a valid external
parameter vector (i.e. one that fulfills all constraints.

For more background see :ref:`implementation_of_constraints`.

The reparametrization from internal can be broken down into three separate steps:

- Writing values from the internal parameter vector into an array that is as long as the
  external parameters and contains NaNs or values to which parameters have been fixed.
  We call this step `pre_replace`.
- Transforming slices of the resulting vector with kernel transformations. Note that
  this step does not change the length. All kernel transformations have as many input
  as output parameters and are invertible. We call this step `transformation`. The
  resulting vector might still contrain NaNs.
- Fill the NaNs by duplicating values of the transformed parameter vector. We call this
  step `post_replace`

In the following, let n_external be the length of th external parameter vector and
n_internal the length of the internal parameter vector.

"""

from dataclasses import dataclass
from functools import partial
from typing import Callable

import numpy as np

import optimagic.parameters.kernel_transformations as kt
from optimagic.parameters.process_constraints import process_constraints


def get_space_converter(
    internal_params,
    internal_constraints,
):
    """Get functions to convert between in-/external space of params and derivatives.

    In the internal parameter space the optimization problem is unconstrained except
    for bounds.

    Args:
        internal_params (InternalParams): Dataclass with internal parameter values and
            bounds.
        internal_constraints (list): List of constraints with processed selector fields.

    Returns:
        SpaceConverter: The space converter.
        InternalParams: Dataclass with entries:
            - value (np.ndarray): Internal parameter values.
            - lower_bounds (np.ndarray | None): Lower bounds on the internal params.
            - upper_bounds (np.ndarray | None): Upper bounds on the internal params.
            - soft_lower_bounds (np.ndarray | None): Soft lower bounds on the internal
              params.
            - soft_upper_bounds (np.ndarray | None): Soft upper bounds on the internal
              params.
            - name (list): List of names of the external parameters.
            - free_mask (np.ndarray): Boolean mask representing which external parameter
              is free.

    """
    transformations, constr_info = process_constraints(
        constraints=internal_constraints,
        params_vec=internal_params.values,
        lower_bounds=internal_params.lower_bounds,
        upper_bounds=internal_params.upper_bounds,
        param_names=internal_params.names,
    )
    _params_to_internal = partial(
        reparametrize_to_internal,
        internal_free=constr_info["internal_free"],
        transformations=transformations,
    )

    _params_from_internal = partial(
        reparametrize_from_internal,
        fixed_values=constr_info["internal_fixed_values"],
        pre_replacements=constr_info["pre_replacements"],
        transformations=transformations,
        post_replacements=constr_info["post_replacements"],
    )

    _dim_internal = int(constr_info["internal_free"].sum())

    _pre_replace_jac = pre_replace_jacobian(
        pre_replacements=constr_info["pre_replacements"], dim_in=_dim_internal
    )

    _post_replace_jac = post_replace_jacobian(
        post_replacements=constr_info["post_replacements"]
    )

    _derivative_to_internal = partial(
        convert_external_derivative_to_internal,
        fixed_values=constr_info["internal_fixed_values"],
        pre_replacements=constr_info["pre_replacements"],
        transformations=transformations,
        is_fixed_to_value=constr_info["is_fixed_to_value"],
        pre_replace_jac=_pre_replace_jac,
        post_replace_jac=_post_replace_jac,
    )

    _linearize = partial(
        linearize_params_from_internal,
        fixed_values=constr_info["internal_fixed_values"],
        pre_replacements=constr_info["pre_replacements"],
        transformations=transformations,
        pre_replace_jac=_pre_replace_jac,
        post_replace_jac=_post_replace_jac,
        is_identity=not internal_constraints,
    )

    _has_transforming_constraints = bool(transformations)

    converter = SpaceConverter(
        params_to_internal=_params_to_internal,
        params_from_internal=_params_from_internal,
        derivative_to_internal=_derivative_to_internal,
        linearize=_linearize,
        has_transforming_constraints=_has_transforming_constraints,
        has_nonlinear_transformations=any(
            constr["type"] != "linear" for constr in transformations
        ),
    )

    free_mask = constr_info["internal_free"]
    if (
        internal_params.soft_lower_bounds is not None
        and not _has_transforming_constraints
    ):
        _soft_lower = internal_params.soft_lower_bounds[free_mask]
    else:
        _soft_lower = None

    if (
        internal_params.soft_upper_bounds is not None
        and not _has_transforming_constraints
    ):
        _soft_upper = internal_params.soft_upper_bounds[free_mask]
    else:
        _soft_upper = None

    params = InternalParams(
        values=converter.params_to_internal(internal_params.values),
        lower_bounds=constr_info["lower_bounds"],
        upper_bounds=constr_info["upper_bounds"],
        names=internal_params.names,
        free_mask=free_mask,
        soft_lower_bounds=_soft_lower,
        soft_upper_bounds=_soft_upper,
    )
    return converter, params


@dataclass(frozen=True)
class SpaceConverter:
    params_to_internal: Callable
    params_from_internal: Callable
    derivative_to_internal: Callable
    linearize: Callable
    has_transforming_constraints: bool
    has_nonlinear_transformations: bool


@dataclass(frozen=True)
class SpaceLinearization:
    r"""Derivatives of the reparametrization at one internal parameter vector.

    Denote by :math:`c` the criterion function and by :math:`g` the reparametrization
    that maps internal parameters :math:`x` to external parameters :math:`g(x)`. The
    second derivative of :math:`f := c \circ g` is

    .. math::
        \nabla^2 f(x) = J^\top \, \nabla^2 c(g(x)) \, J
            + \sum_k \frac{\partial c}{\partial g_k}(g(x)) \, \nabla^2 g_k(x) \,,

    where :math:`J` is the Jacobian of :math:`g` at :math:`x`. The second term is
    called curvature. It is zero if :math:`g` is linear.

    """

    jacobian: np.ndarray | None = None
    """Jacobian of the reparametrization with shape (n_external, n_internal). None if
    the reparametrization is the identity."""

    curvature: np.ndarray | None = None
    """Second derivatives of the reparametrization, weighted with the gradient of the
    criterion function. Has shape (n_internal, n_internal). None if the
    reparametrization is linear."""

    def hessian_to_internal(self, external_hessian: np.ndarray) -> np.ndarray:
        """Convert an external Hessian of shape (n_external, n_external)."""
        out = external_hessian
        if self.jacobian is not None:
            out = self.jacobian.T @ out @ self.jacobian
        if self.curvature is not None:
            out = out + self.curvature
        return out

    def direction_from_internal(self, internal_direction: np.ndarray) -> np.ndarray:
        """Convert a direction of shape (n_internal,) to shape (n_external,)."""
        if self.jacobian is None:
            return internal_direction
        return self.jacobian @ internal_direction

    def hessian_product_to_internal(
        self, external_product: np.ndarray, internal_direction: np.ndarray
    ) -> np.ndarray:
        """Convert the product of the external Hessian with a direction.

        Args:
            external_product: Product of the external Hessian with the external
                version of internal_direction. Has shape (n_external,).
            internal_direction: Has shape (n_internal,).

        Returns:
            The product of the internal Hessian with internal_direction. Has shape
                (n_internal,).

        """
        out = external_product
        if self.jacobian is not None:
            out = self.jacobian.T @ out
        if self.curvature is not None:
            out = out + self.curvature @ internal_direction
        return out


def reparametrize_to_internal(
    external,
    internal_free,
    transformations,
):
    """Convert a params DataFrame into a numpy array of internal parameters.

    Args:
        external (np.ndarray or pandas.DataFrmae): 1d array with of external parameter
            values or params DataFrame.
        internal_free (np.ndarray): 1d array of lenth n_external that determines
            which parameters are free.
        transformations (list): Processed transforming constraints.

    Returns:
        internal_params (numpy.ndarray): 1d numpy array of free reparametrized
            parameters.

    """
    with_internal_values = external.copy()

    for constr in transformations:
        func = getattr(kt, f"{constr['type']}_to_internal")

        with_internal_values[constr["index"]] = func(external[constr["index"]], constr)

    internal = with_internal_values[internal_free]

    return internal


def reparametrize_from_internal(
    internal,
    fixed_values,
    pre_replacements,
    transformations,
    post_replacements,
):
    """Convert a numpy array of internal parameters to a params DataFrame.

    Args:
        internal (numpy.ndarray): 1d numpy array with internal parameters
        fixed_values (numpy.ndarray): 1d numpy array of length n_external. It contains
            NaN for parameters that are not fixed and an internal representation of the
            value to which a parameter has been fixed for all others.
        pre_replacements (numpy.ndarray): 1d numpy of length n_external. The i_th
            element in array contains the position of the internal parameter that has to
            be copied to the i_th position of the external parameter vector or -1 if no
            value has to be copied.
        transformations (list): Processed transforming constraints.
        post_replacements (numpy.ndarray): 1d numpy array of lenth n_external. The i_th
            element contains the position a parameter in the transformed parameter
            vector that has to be copied to duplicated and copied to the i_th position
            of the external parameter vector.

    Returns:
        numpy.ndarray: Array with external parameters

    """
    # do pre-replacements
    external_values = pre_replace(internal, fixed_values, pre_replacements)

    # do transformations
    for constr in transformations:
        func = getattr(kt, f"{constr['type']}_from_internal")
        external_values[constr["index"]] = func(
            external_values[constr["index"]], constr
        )

    # do post-replacements
    external_values = post_replace(external_values, post_replacements)

    return external_values


def convert_external_derivative_to_internal(
    external_derivative,
    internal_values,
    fixed_values,
    pre_replacements,
    transformations,
    is_fixed_to_value,
    post_replacements=None,
    pre_replace_jac=None,
    post_replace_jac=None,
):
    r"""Compute the derivative of the criterion utilizing an external derivative.

    Denote by :math:`c` the criterion function which is evaluated on the full
    parameter set. Denote by :math:`g` the paramater transform which maps an
    internal to an external paramter, i.e :math:`g: x \mapsto g(x)`, with
    :math:`x` denoting the internal paramter vector and :math:`g(x)` the
    respective external parameter frame. We are interested in the derivative of
    the composition :math:`f := c \circ g` which maps an internal vector to the
    criterion value. The derivative can be computed using the chain rule, as

    .. math::
        \frac{\mathrm{d}f}{\mathrm{d}x}(x) =
            \frac{\mathrm{d}c}{\mathrm{d}g}(g(x)) \times
            \frac{\mathrm{d}g}{\mathrm{d}x}(x)

    We assume that the user provides the first part of the above product. The
    second part denotes the derivative of the parameter transform from inner
    to external.

    Entries of the external derivative that belong to fixed parameters are ignored. They
    do not influence the result, even if they are infinite or NaN.

    Args:
        external_derivative (numpy.ndarray): The external derivative evaluated at
            external values mapped from ``internal_values``.
        internal_values (numpy.ndarray): 1d numpy array with internal parameters
        fixed_values (numpy.ndarray): 1d numpy array of length n_external. It contains
            NaN for parameters that are not fixed and an internal representation of the
            value to which a parameter has been fixed for all others.
        pre_replacements (numpy.ndarray): 1d numpy of length n_external. The i_th
            element in array contains the position of the internal parameter that has to
            be copied to the i_th position of the external parameter vector or -1 if no
            value has to be copied.
        transformations (list): Processed transforming constraints.
        is_fixed_to_value (np.ndarray): 1d boolean array of length n_external. True for
            fixed parameters and for parameters that are equal to a fixed parameter.
        post_replacements (numpy.ndarray): 1d numpy array of lenth n_external. The i_th
            element contains the position a parameter in the transformed parameter
            vector that has to be copied to duplicated and copied to the i_th position
            of the external parameter vector.
        pre_replace_jac (np.ndarray): 2d Array with the jacobian of pre_replace
        post_replace_jac (np.ndarray): 2d Array with the jacobian post_replace

    Returns:
        deriv (numpy.ndarray): The gradient or Jacobian.

    """
    dim_in = len(internal_values)

    pre_replaced = pre_replace(internal_values, fixed_values, pre_replacements)

    if post_replacements is None and post_replace_jac is None:
        raise ValueError(
            "either post_replacements or post_replace_jac must be specified."
        )

    if pre_replace_jac is None:
        pre_replace_jac = pre_replace_jacobian(pre_replacements, dim_in)

    if post_replace_jac is None:
        post_replace_jac = post_replace_jacobian(post_replacements)

    transform_jac = transformation_jacobian(transformations, pre_replaced)

    external_derivative = np.atleast_2d(external_derivative)

    # The derivative of a fixed parameter with respect to the internal parameters is
    # zero. Multiplying it with infinite or NaN entries of the external derivative would
    # spread NaNs to the whole result.
    if is_fixed_to_value.any():
        external_derivative = np.where(is_fixed_to_value, 0, external_derivative)

    tall_external = external_derivative.shape[0] > external_derivative.shape[1]

    mat_list = [
        external_derivative,
        post_replace_jac,
        transform_jac,
        pre_replace_jac,
    ]

    if tall_external:
        deriv = _multiply_from_right(mat_list)
    else:
        deriv = _multiply_from_left(mat_list)

    # return gradient with shape (len(params),)
    if deriv.shape[0] == 1:
        deriv = deriv.flatten()
    return deriv


def linearize_params_from_internal(
    internal_values,
    external_gradient,
    fixed_values,
    pre_replacements,
    transformations,
    pre_replace_jac,
    post_replace_jac,
    is_identity,
    internal_gradient=None,
):
    r"""Calculate what is needed to convert second derivatives at one point.

    The gradient of the criterion function is only needed for nonlinear
    transformations. It can be provided with respect to the external or internal
    parameters. The external gradient is preferred.

    The external gradient cannot always be recovered from the internal one, because
    there can be fewer internal than external parameters. However, any vector
    :math:`\lambda` that solves :math:`J^\top \lambda = \nabla f(x)` leads to the same
    curvature term: Two solutions only differ by a vector that is orthogonal to the set
    of external parameters that satisfy the constraints. This set is flat for all
    constraints that are implemented via reparametrizations. For example, the entries
    of a probability constraint always have the same sum. Thus, the external parameters
    have no curvature in this direction.

    Args:
        internal_values (np.ndarray): 1d numpy array with internal parameters.
        external_gradient (np.ndarray | None): Gradient of the criterion function with
            respect to the external parameters. Has shape (n_external,).
        fixed_values (np.ndarray): See :func:`pre_replace`.
        pre_replacements (np.ndarray): See :func:`pre_replace`.
        transformations (list): Processed transforming constraints.
        pre_replace_jac (np.ndarray): 2d Array with the jacobian of pre_replace.
        post_replace_jac (np.ndarray): 2d Array with the jacobian of post_replace.
        is_identity (bool): Whether there are no constraints, such that internal and
            external parameters are the same.
        internal_gradient (np.ndarray | None): Gradient of the criterion function with
            respect to the internal parameters. Has shape (n_internal,). Only used if
            external_gradient is None.

    Returns:
        SpaceLinearization: The Jacobian and the curvature of the reparametrization.

    """
    if is_identity:
        return SpaceLinearization()

    pre_replaced = pre_replace(internal_values, fixed_values, pre_replacements)
    transform_jac = transformation_jacobian(transformations, pre_replaced)
    jacobian = post_replace_jac @ transform_jac @ pre_replace_jac

    nonlinear = [constr for constr in transformations if constr["type"] != "linear"]
    if not nonlinear:
        return SpaceLinearization(jacobian=jacobian)

    if external_gradient is None:
        if internal_gradient is None:
            raise ValueError(
                "The conversion of second derivatives needs a gradient if there are "
                "nonlinear transformations."
            )
        external_gradient = np.linalg.lstsq(jacobian.T, internal_gradient)[0]

    # derivative with respect to the parameters before the post-replacements
    transformed_gradient = external_gradient @ post_replace_jac

    dim = len(pre_replaced)
    curvature = np.zeros((dim, dim))
    for constr in nonlinear:
        index = constr["index"]
        func = getattr(kt, f"{constr['type']}_from_internal_weighted_hessian")
        curvature[np.ix_(index, index)] = func(
            pre_replaced[index], constr, transformed_gradient[index]
        )

    return SpaceLinearization(
        jacobian=jacobian,
        curvature=pre_replace_jac.T @ curvature @ pre_replace_jac,
    )


def _multiply_from_left(mat_list):
    """Multiply all matrices in the list, starting from the left.

    Note that this only affects the order in which the pairwise multiplications happen,
    not the actual result.

    """
    out = mat_list[0]
    for mat in mat_list[1:]:
        out = out @ mat
    return out


def _multiply_from_right(mat_list):
    """Multiply all matrices in the list, starting from the right.

    Note that this only affects the order in which the pairwise multiplications happen,
    not the actual result.

    """
    out = mat_list[-1]
    for mat in reversed(mat_list[:-1]):
        out = mat @ out
    return out


def pre_replace(internal_values, fixed_values, pre_replacements):
    """Return pre-replaced parameters.

    Args:
        internal (numpy.ndarray): 1d numpy array with internal parameter.
        fixed_values (numpy.ndarray): 1d numpy array of length n_external. It contains
            NaN for parameters that are not fixed and an internal representation of the
            value to which a parameter has been fixed for all others.
        pre_replacements (numpy.ndarray): 1d numpy of length n_external. The i_th
            element in array contains the position of the internal parameter that has to
            be copied to the i_th position of the external parameter vector or -1 if no
            value has to be copied.

    Returns:
        pre_replaced (numpy.ndarray): 1d numpy array with pre-replaced params.


    Examples:
        >>> internal_values = np.array([1., 2.])
        >>> fixed_values = np.array([np.nan, 0, np.nan])
        >>> pre_replacements = np.array([1, -1, 0])
        >>> pre_replace(internal_values, fixed_values, pre_replacements)
        array([2., 0., 1.])

    """
    pre_replaced = fixed_values.copy()

    mask = pre_replacements >= 0
    positions = pre_replacements[mask]
    pre_replaced[mask] = internal_values[positions]
    return pre_replaced


def pre_replace_jacobian(pre_replacements, dim_in):
    """Return Jacobian of pre-replacement step.

    Remark. The function ``pre_replace`` can have ``np.nan`` in its output. In
    this case we know from the underlying structure that the derivative of this
    output with respect to any of the inputs is zero. Here we use this additional
    knowledge; however, when the derivative is computed using a numerical
    differentiation technique this will not be the case. Thus the numerical
    derivative can differ from the derivative here in these cases.

    Args:
        pre_replacements (numpy.ndarray): 1d numpy of length n_external. The i_th
            element in array contains the position of the internal parameter that has to
            be copied to the i_th position of the external parameter vector or -1 if no
            value has to be copied.
        dim_in (int): Dimension of the internal parameters.

    Returns:
        jacobian (np.ndarray): The jacobian.

    Examples:
        >>> # Note: The example is the same as in the doctest of pre_replace
        >>> pre_replacements = np.array([1, -1, 0])
        >>> pre_replace_jacobian(pre_replacements, 2)
        array([[0., 1.],
               [0., 0.],
               [1., 0.]])

    """
    dim_out = len(pre_replacements)
    mask = pre_replacements >= 0
    position_in = pre_replacements[mask]
    position_out = np.arange(dim_out)[mask]

    jacobian = np.zeros((dim_out, dim_in))
    jacobian[position_out, position_in] = 1
    return jacobian


def transformation_jacobian(transformations, pre_replaced):
    """Return Jacobian of constraint transformation step.

    The Jacobian of the constraint transformation step is build as a block matrix
    of either identity matrices, in the case when the external parameter equals
    the internal parameter, or, of the Jacobians of the specific kernel transforms,
    in case the external paramater is a transformed version of the internal.

    Args:
        transformations (list): Processed transforming constraints.
        pre_replaced (numpy.ndarray): 1d numpy array with pre-replaced params.
        dim (int): The dimension of the external parameters.

    Returns:
        jacobian (numpy.ndarray): The Jacobian.

    """
    dim = len(pre_replaced)
    jacobian = np.eye(dim)

    for constr in transformations:
        block_indices = constr["index"]
        jacobian_func = getattr(kt, f"{constr['type']}_from_internal_jacobian")
        jac = jacobian_func(pre_replaced[block_indices], constr)
        jacobian[np.ix_(block_indices, block_indices)] = jac

    return jacobian


def post_replace(external_values, post_replacements):
    """Return post-replaed parameters.

    Args:
        external_values (numpy.ndarray): 1d numpy array of external params.
        post_replacements (numpy.ndarray): 1d numpy array of lenth n_external. The i_th
            element contains the position a parameter in the transformed parameter
            vector that has to be copied to duplicated and copied to the i_th position
            of the external parameter vector.

    Returns:
        post_replaced (numpy.ndarray): 1d numpy array with post-replaced params.

    Examples:
        >>> external_values = np.array([3., 4., np.nan])
        >>> post_replacements = np.array([-1, -1, 1])
        >>> post_replace(external_values, post_replacements)
        array([3., 4., 4.])

    """
    post_replaced = external_values.copy()

    mask = post_replacements >= 0
    positions = post_replacements[mask]
    post_replaced[mask] = post_replaced[positions]
    return post_replaced


def post_replace_jacobian(post_replacements):
    """Return Jacobian of post-replacement step.

    Args:
        post_replacements (numpy.ndarray): 1d numpy array of lenth n_external. The i_th
            element contains the position a parameter in the transformed parameter
            vector that has to be copied to duplicated and copied to the i_th position
            of the external parameter vector.
        dim (int): The dimension of the external parameters.

    Returns:
        jacobian (np.ndarray): The Jacobian.

    Examples:
        >>> # Note: the example is the same as in the doctest of post_replace
        >>> post_replacements = np.array([-1, -1, 1])
        >>> post_replace_jacobian(post_replacements)
        array([[1., 0., 0.],
               [0., 1., 0.],
               [0., 1., 0.]])

    """
    dim = len(post_replacements)
    mask = post_replacements >= 0
    positions_in = post_replacements[mask]
    positions_out = np.arange(dim)[mask]

    jacobian = np.eye(dim)
    jacobian[positions_out, :] *= 0
    jacobian[positions_out, positions_in] = 1
    return jacobian


@dataclass(frozen=True)
class InternalParams:
    values: np.ndarray
    lower_bounds: np.ndarray | None
    upper_bounds: np.ndarray | None
    soft_lower_bounds: np.ndarray | None = None
    soft_upper_bounds: np.ndarray | None = None
    names: list | None = None
    free_mask: np.ndarray | None = None
