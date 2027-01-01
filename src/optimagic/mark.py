from functools import wraps
from typing import Any, Callable, ParamSpec, Protocol, TypeVar, cast

import pydantic

from optimagic.exceptions import InvalidAlgoOptionError
from optimagic.optimization.algorithm import AlgoInfo
from optimagic.typing import (
    DEFAULT_PYDANTIC_CONFIG,
    AggregationLevel,
    validated_dataclass,
)

P = ParamSpec("P")


ScalarFuncT = TypeVar("ScalarFuncT", bound=Callable[..., Any])
VectorFuncT = TypeVar("VectorFuncT", bound=Callable[..., Any])
FuncT = TypeVar("FuncT", bound=Callable[..., Any])


def scalar(func: ScalarFuncT) -> ScalarFuncT:
    """Mark a function as a scalar function."""
    return _mark_problem_type(func, AggregationLevel.SCALAR)


def least_squares(func: VectorFuncT) -> VectorFuncT:
    """Mark a function as a least squares function."""
    return _mark_problem_type(func, AggregationLevel.LEAST_SQUARES)


def likelihood(func: VectorFuncT) -> VectorFuncT:
    """Mark a function as a likelihood function."""
    return _mark_problem_type(func, AggregationLevel.LIKELIHOOD)


class _MarkedFunction(Protocol):
    """A callable that carries the problem type set by the mark decorators."""

    _problem_type: AggregationLevel


def _mark_problem_type(func: FuncT, problem_type: AggregationLevel) -> FuncT:
    """Attach problem_type to func or, if that fails, to a wrapper around func."""
    try:
        cast(_MarkedFunction, func)._problem_type = problem_type
    except Exception:

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        cast(_MarkedFunction, wrapper)._problem_type = problem_type
        return cast(FuncT, wrapper)
    return func


# TODO: I get an error when adding bound=Algorithm to AlgorithmSubclass. Why?
AlgorithmSubclass = TypeVar("AlgorithmSubclass")


def minimizer(
    name: str,
    solver_type: AggregationLevel,
    is_available: bool,
    is_global: bool,
    needs_jac: bool,
    needs_hess: bool,
    needs_bounds: bool,
    supports_parallelism: bool,
    supports_bounds: bool,
    supports_infinite_bounds: bool,
    supports_linear_constraints: bool,
    supports_nonlinear_constraints: bool,
    disable_history: bool = False,
    experimental: bool = False,
    supports_hessp: bool = False,
) -> Callable[[AlgorithmSubclass], AlgorithmSubclass]:
    """Mark an algorithm as a optimagic minimizer and add AlgoInfo.

    The decorated class gets an ``__init__`` that uses pydantic to validate and convert
    the algorithm options according to their type annotations whenever an instance is
    created.

    Args:
        name: The name of the algorithm as a string. Used in error messages, warnings
            and the OptimizeResult.
        solver_type: The type of optimization problem the algorithm solves. Used to
            distinguish between scalar, least-squares and likelihood optimizers. Can
            take the values AggregationLevel.SCALAR, AggregationLevel.LEAST_SQUARES and
            AggregationLevel.LIKELIHOOD.
        is_available: Whether the algorithm is installed.
        is_global: Whether the algorithm is a global optimizer.
        needs_jac: Whether the algorithm needs some kind of first derivative. This needs
            to be True if the algorithm uses `jac` or `fun_and_jac`.
        needs_hess: Whether the algorithm needs some kind of second derivative. This
            needs to be True if the algorithm uses `hess` or `hessp`. There is no
            fallback to numerical second derivatives, i.e. users have to provide `hess`
            (or `hessp`, see supports_hessp) to use the algorithm. Second derivatives
            are only available for the scalar objective value, so solver_type has to be
            AggregationLevel.SCALAR.
        needs_bounds: Whether the algorithm needs bounds to run. This is different from
            supports_bounds in that algorithms that support bounds can run without
            requiring them.
        supports_parallelism: Whether the algorithm supports parallelism. This needs to
            be True if the algorithm previously took `n_cores` and/or `batch_evaluator`
            as arguments.
        supports_bounds: Whether the algorithm supports bounds. This needs to be True
            if the algorithm previously took `lower_bounds` and/or `upper_bounds` as
            arguments.
        supports_infinite_bounds: Whether the algorithm supports infinite values in
            bounds.
        supports_linear_constraints: Whether the algorithm supports linear constraints.
            This is not yet implemented and will be False for all currently wrapped
            algorithms.
        supports_nonlinear_constraints: Whether the algorithm supports nonlinear
            constraints. This needs to be True if the algorithm previously took
            `nonlinear_constraints` as an argument.
        disable_history: Whether the algorithm should disable history collection.
        experimental: Whether the algorithm is experimental and should skip tests.
        supports_hessp: Whether products of the Hessian with a vector are sufficient
            for an algorithm with needs_hess=True. If True, users have to provide `hess`
            or `hessp`. If False, they have to provide `hess`.

    """

    def make_error(e: pydantic.ValidationError) -> Exception:
        msg = f"The following options of the algorithm {name} are invalid:\n\n{e}"
        return InvalidAlgoOptionError(msg)

    def decorator(cls: AlgorithmSubclass) -> AlgorithmSubclass:
        algo_info = AlgoInfo(
            name=name,
            solver_type=solver_type,
            is_available=is_available,
            is_global=is_global,
            needs_jac=needs_jac,
            needs_hess=needs_hess,
            needs_bounds=needs_bounds,
            supports_parallelism=supports_parallelism,
            supports_bounds=supports_bounds,
            supports_infinite_bounds=supports_infinite_bounds,
            supports_linear_constraints=supports_linear_constraints,
            supports_nonlinear_constraints=supports_nonlinear_constraints,
            disable_history=disable_history,
            experimental=experimental,
            supports_hessp=supports_hessp,
        )
        out = validated_dataclass(
            config=DEFAULT_PYDANTIC_CONFIG, make_error=make_error
        )(cast("type[Any]", cls))
        out.__algo_info__ = algo_info
        return cast("AlgorithmSubclass", out)

    return decorator
