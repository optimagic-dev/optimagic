"""Aggregate the multiple parameter and function output conversions into on."""

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from optimagic.parameters.bounds import get_internal_bounds
from optimagic.parameters.constraints import resolve_constraints, to_legacy_dicts
from optimagic.parameters.scale_conversion import ScaleConverter, get_scale_converter
from optimagic.parameters.space_conversion import (
    InternalParams,
    SpaceLinearization,
    get_space_converter,
)
from optimagic.parameters.tree_conversion import (
    get_hessian_flatten,
    get_hessian_product_flatten,
    get_tree_converter,
)
from optimagic.typing import AggregationLevel, PyTree


def get_converter(
    params,
    constraints,
    bounds,
    func_eval,
    solver_type,
    scaling=None,
    derivative_eval=None,
    add_soft_bounds=False,
):
    """Get a converter between external and internal params and internal params.

    This combines the following conversions:
    - Flattening parameters provided as pytrees (tree_conversion)
    - Enforcing constraints via reparametrizations (space_conversion)
    - Scaling of the parameter space (scale_conversion)

    The resulting converter can transform parameters, function outputs and derivatives.

    If possible, fast paths for some or all transformations are chosen.

    Args:
        params (pytree): The user provided parameters.
        constraints (list): The user provided constraints as list of Constraint
            objects.
        bounds (Bounds): The user provided bounds.
        func_eval (float or pytree): An evaluation of ``func`` at ``params``.
            Used to flatten the derivative output.
        solver_type: Used to determine how the derivative output has to be
            transformed for the optimzer.
        scaling (ScalingOptions | None): Scaling options. If None, no scaling is
            performed.
        derivative_eval (dict, pytree or None): Evaluation of the derivative of
            func at params. Used for consistency checks.
        add_soft_bounds (bool): Whether soft bounds should be added to the
            internal_params

    Returns:
        Converter: NamedTuple with methods to convert between internal and external
            parameters, derivatives and function outputs.
        InternalParams: NamedTuple with internal parameter values, lower_bounds and
            upper_bounds.

    """
    constraints = [] if constraints is None else constraints

    fast_path = _is_fast_path(
        params=params,
        constraints=constraints,
        solver_type=solver_type,
        scaling=scaling,
        derivative_eval=derivative_eval,
        add_soft_bounds=add_soft_bounds,
    )
    if fast_path:
        return _get_fast_path_converter(
            params=params,
            bounds=bounds,
            solver_type=solver_type,
        )

    tree_converter, internal_params = get_tree_converter(
        params=params,
        bounds=bounds,
        func_eval=func_eval,
        derivative_eval=derivative_eval,
        solver_type=solver_type,
        add_soft_bounds=add_soft_bounds,
    )

    resolved_constraints = resolve_constraints(
        constraints=constraints,
        params=params,
        tree_converter=tree_converter,
        param_names=internal_params.names,
    )

    # Temporary seam during the constraints refactoring: checking and consolidation
    # still work on the deprecated dictionary representation of constraints.
    flat_constraints = to_legacy_dicts(resolved_constraints)

    space_converter, internal_params = get_space_converter(
        internal_params=internal_params, internal_constraints=flat_constraints
    )

    scale_converter, scaled_params = get_scale_converter(
        internal_params=internal_params,
        scaling=scaling,
    )

    def _params_to_internal(params):
        x_flat = tree_converter.params_flatten(params)
        x_internal = space_converter.params_to_internal(x_flat)
        x_scaled = scale_converter.params_to_internal(x_internal)
        return x_scaled

    def _params_from_internal(x, return_type="tree"):
        x_unscaled = scale_converter.params_from_internal(x)
        x_external = space_converter.params_from_internal(x_unscaled)

        x_tree = tree_converter.params_unflatten(x_external)
        if return_type == "tree":
            out = x_tree
        elif return_type == "tree_and_flat":
            out = x_tree, x_external
        elif return_type == "flat":
            out = x_external
        else:
            msg = (
                f"Invalid return type: {return_type}. Must be one of 'tree', 'flat', "
                "'tree_and_flat'"
            )
            raise ValueError(msg)
        return out

    def _derivative_to_internal(derivative_eval, x, jac_is_flat=False):
        if jac_is_flat:
            jacobian = derivative_eval
        else:
            jacobian = tree_converter.derivative_flatten(derivative_eval)
        x_unscaled = scale_converter.params_from_internal(x)
        jac_with_space_conversion = space_converter.derivative_to_internal(
            jacobian, x_unscaled
        )
        jac_with_unscaling = scale_converter.derivative_to_internal(
            jac_with_space_conversion
        )
        return jac_with_unscaling

    def _get_hessian_converter(x, external_gradient=None, internal_gradient=None):
        if external_gradient is not None:
            external_gradient = tree_converter.derivative_flatten(external_gradient)
        if internal_gradient is not None:
            internal_gradient = scale_converter.derivative_from_internal(
                internal_gradient
            )
        linearization = space_converter.linearize(
            scale_converter.params_from_internal(x),
            external_gradient=external_gradient,
            internal_gradient=internal_gradient,
        )
        return HessianConverter(
            hessian_flatten=tree_converter.hessian_flatten,
            hessian_product_flatten=tree_converter.hessian_product_flatten,
            params_unflatten=tree_converter.params_unflatten,
            linearization=linearization,
            scale_converter=scale_converter,
        )

    internal_params = replace(scaled_params, free_mask=internal_params.free_mask)

    converter = Converter(
        params_to_internal=_params_to_internal,
        params_from_internal=_params_from_internal,
        derivative_to_internal=_derivative_to_internal,
        has_transforming_constraints=space_converter.has_transforming_constraints,
        get_hessian_converter=_get_hessian_converter,
        needs_gradient_for_hessian=space_converter.has_nonlinear_transformations,
    )

    return converter, internal_params


@dataclass(frozen=True)
class HessianConverter:
    """Convert second derivatives of a scalar function at one parameter vector.

    The conversions apply the chain rule for the flattening of params, the
    reparametrizations that enforce constraints and the scaling. What they need to know
    about the reparametrizations only depends on the parameter vector. It is calculated
    once, such that many products of the Hessian with different directions can be
    converted efficiently.

    """

    hessian_flatten: Callable[[PyTree], NDArray[np.float64]]
    hessian_product_flatten: Callable[[PyTree], NDArray[np.float64]]
    params_unflatten: Callable[[NDArray[np.float64]], PyTree]
    linearization: SpaceLinearization = SpaceLinearization()
    scale_converter: ScaleConverter = ScaleConverter(factor=None, offset=None)

    def hessian_to_internal(self, hessian_eval: PyTree) -> NDArray[np.float64]:
        """Convert the output of the user provided hess.

        Args:
            hessian_eval: Hessian with respect to the external parameters, as a block
                pytree or as a matrix.

        Returns:
            The Hessian with respect to the internal parameters. Has shape
                (n_internal, n_internal).

        """
        flat = self.hessian_flatten(hessian_eval)
        unscaled = self.linearization.hessian_to_internal(flat)
        return self.scale_converter.hessian_to_internal(unscaled)

    def direction_from_internal(self, direction: NDArray[np.float64]) -> PyTree:
        """Convert a direction to the external parameter space.

        Args:
            direction: Direction in the internal parameter space. Has shape
                (n_internal,).

        Returns:
            The direction in which the external parameters move if the internal
                parameters move in the given direction. A pytree with the same
                structure as params.

        """
        unscaled = self.scale_converter.direction_from_internal(direction)
        flat = self.linearization.direction_from_internal(unscaled)
        return self.params_unflatten(flat)

    def hessian_product_to_internal(
        self, product_eval: PyTree, direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Convert the output of the user provided hessp.

        Args:
            product_eval: Product of the Hessian with respect to the external
                parameters with the external version of direction. A pytree with the
                same structure as params.
            direction: Direction in the internal parameter space. Has shape
                (n_internal,).

        Returns:
            The product of the Hessian with respect to the internal parameters with
                direction. Has shape (n_internal,).

        """
        flat = self.hessian_product_flatten(product_eval)
        unscaled = self.linearization.hessian_product_to_internal(
            flat, self.scale_converter.direction_from_internal(direction)
        )
        return self.scale_converter.derivative_to_internal(unscaled)


@dataclass(frozen=True)
class Converter:
    params_to_internal: Callable
    params_from_internal: Callable
    derivative_to_internal: Callable
    has_transforming_constraints: bool
    get_hessian_converter: Callable[..., HessianConverter]
    """Get the :class:`HessianConverter` for the internal parameter vector ``x``. If
    ``needs_gradient_for_hessian`` is True, the gradient at ``x`` has to be provided,
    either as ``external_gradient`` (as returned by the user provided function) or as
    ``internal_gradient`` (with respect to the internal parameters)."""

    needs_gradient_for_hessian: bool
    """Whether the conversion of second derivatives needs the gradient. This is the
    case if a constraint is enforced by a nonlinear reparametrization."""


def _fast_params_from_internal(x, return_type="tree"):
    x = x.astype(float)
    if return_type == "tree_and_flat":
        return x, x
    else:
        return x


def _get_fast_path_converter(params, bounds, solver_type):
    def _fast_derivative_to_internal(
        derivative_eval,
        x,  # noqa: ARG001
        jac_is_flat=True,  # noqa: ARG001
    ):
        # make signature compatible with non-fast path
        return derivative_eval

    hessian_converter = HessianConverter(
        hessian_flatten=get_hessian_flatten(params, n_params=len(params)),
        hessian_product_flatten=get_hessian_product_flatten(n_params=len(params)),
        params_unflatten=_fast_params_from_internal,
    )

    def _fast_get_hessian_converter(
        x,  # noqa: ARG001
        external_gradient=None,  # noqa: ARG001
        internal_gradient=None,  # noqa: ARG001
    ):
        return hessian_converter

    converter = Converter(
        params_to_internal=lambda params: params.astype(float),
        params_from_internal=_fast_params_from_internal,
        derivative_to_internal=_fast_derivative_to_internal,
        has_transforming_constraints=False,
        get_hessian_converter=_fast_get_hessian_converter,
        needs_gradient_for_hessian=False,
    )

    lower_bounds, upper_bounds = get_internal_bounds(params=params, bounds=bounds)

    internal_params = InternalParams(
        values=params.astype(float),
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        free_mask=np.full(len(params), True),
        names=[str(i) for i in range(len(params))],
    )
    return converter, internal_params


def _is_fast_path(
    params,
    constraints,
    solver_type,
    scaling,
    derivative_eval,
    add_soft_bounds,
):
    if not _is_1d_arr(params):
        return False
    if constraints:
        return False

    if scaling is not None:
        return False

    if not _is_fast_deriv_eval(derivative_eval, solver_type):
        return False

    if add_soft_bounds:
        return False

    return True


def _is_fast_deriv_eval(d, solver_type):
    # this is the case if no or closed form derivatives are used
    if d is None:
        return True

    if solver_type == AggregationLevel.SCALAR:
        if not _is_1d_arr(d):
            return False
    else:
        if not _is_2d_arr(d):
            return False

    return True


def _is_1d_arr(candidate):
    return isinstance(candidate, np.ndarray) and candidate.ndim == 1


def _is_2d_arr(candidate):
    return isinstance(candidate, np.ndarray) and candidate.ndim == 2
