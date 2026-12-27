import numpy as np
import pandas as pd
import pytest

from estimagic.lollipop_plot import lollipop_plot


def test_lollipop_plot_runs():
    df = pd.DataFrame(
        np.arange(12).reshape(4, 3),
        index=pd.MultiIndex.from_tuples([(0, "a"), ("b", 1), ("a", "b"), (2, 3)]),
        columns=["a", "b", "c"],
    )

    for grid in [True, False]:
        lollipop_plot(df, combine_plots_in_grid=grid)


@pytest.mark.parametrize("grid", [True, False])
@pytest.mark.parametrize("plot_bar", [True, False])
def test_lollipop_plot_optional_bar(grid, plot_bar):
    data = pd.DataFrame({"a": [1.0, 2.0]})
    result = lollipop_plot(data, plot_bar=plot_bar, combine_plots_in_grid=grid)

    figure = result if grid else result["a"]
    expected = ["scatter", "bar"] if plot_bar else ["scatter"]
    assert [trace.type for trace in figure.data] == expected
    assert figure.data[0].mode == "markers"
