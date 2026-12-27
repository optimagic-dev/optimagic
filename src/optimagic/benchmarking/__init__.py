"""Classes for defining benchmark problems and for working with benchmark results.

The functions for running and analyzing benchmarks, e.g. ``get_benchmark_problems`` and
``run_benchmark``, are available directly in ``optimagic``.

"""

from optimagic.benchmarking.benchmark_problem import (
    BenchmarkFunction,
    BenchmarkProblem,
    BenchmarkSolution,
)
from optimagic.benchmarking.benchmark_result import BenchmarkResult
from optimagic.benchmarking.noise import (
    AdditiveBenchmarkNoise,
    BenchmarkNoise,
    MultiplicativeBenchmarkNoise,
)
from optimagic.benchmarking.scaling import BenchmarkScaler, LinspaceBenchmarkScaler

__all__ = [
    "AdditiveBenchmarkNoise",
    "BenchmarkFunction",
    "BenchmarkNoise",
    "BenchmarkProblem",
    "BenchmarkResult",
    "BenchmarkScaler",
    "BenchmarkSolution",
    "LinspaceBenchmarkScaler",
    "MultiplicativeBenchmarkNoise",
]
