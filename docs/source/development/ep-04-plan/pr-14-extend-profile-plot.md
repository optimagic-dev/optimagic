# 14. Extend `profile_plot`

**Needs:** [12](pr-12-judging-results-and-cost-models.md).

## Changes

All changes in the section on [`profile_plot`](#ep04-profile-plot). Data profiles are
[not added](#ep04-data-profiles). The documentation of `profile_plot` says what replaces
them and shows how to build one from `return_data=True`.

## Files

`visualization/profile_plot.py`, `visualization/backends.py`.

## Done when

The lines, including the point where they become dashed, are tested on a small example.
Plots work with all backends for one and several tolerances.
