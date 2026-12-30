# 10. Switch to the new logger, remove the old code

**Needs:** [9](pr-09-plots-with-logs.md). It should be merged after
[#743](https://github.com/optimagic-dev/optimagic/pull/743), which removes deprecated
code for logging.

## Changes

A path creates a `FileLogger`. Remove the old classes, the code for old logs in the
plots, and the dependency on `sqlalchemy`. Removed names raise an error with the new
code. Update the reference and add a note to the section on logging in
[EP-02](#eeptyping).

## Files

`logging/`, `optimization/optimization_logging.py`,
`optimization/create_optimization_problem.py`, `visualization/history_plots.py`,
`pyproject.toml`, `docs/source/reference/index.md`, `CHANGES.md`.

## Done when

`sqlalchemy` does not appear in the code or in the environments. `estimate_ml` and
`estimate_msm` work with a log. Tests cover the errors for all removed names and for an
old log file. The content of the file does not change after `minimize` has returned.
