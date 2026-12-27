import optimagic as om


def test_benchmark_classes_are_only_exported_in_the_namespace():
    assert set(om.benchmarking.__all__) == {
        "AdditiveBenchmarkNoise",
        "BenchmarkFunction",
        "BenchmarkNoise",
        "BenchmarkProblem",
        "BenchmarkResult",
        "BenchmarkScaler",
        "BenchmarkSolution",
        "LinspaceBenchmarkScaler",
        "MultiplicativeBenchmarkNoise",
    }
    for name in om.benchmarking.__all__:
        assert hasattr(om.benchmarking, name)
        assert not hasattr(om, name)


def test_benchmark_functions_stay_at_the_top_level():
    assert callable(om.get_benchmark_problems)
    assert callable(om.run_benchmark)
