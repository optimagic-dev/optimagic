# Changes

This is a record of all past optimagic releases and what went into them in reverse
chronological order. We follow [semantic versioning](https://semver.org/) and all
releases are available on [Anaconda.org](https://anaconda.org/optimagic-dev/optimagic).


## Unreleased

This release **removes all functionality that was deprecated in version `0.5.0`**, adds
experimental support for **SciPy-style callbacks**, replaces pybaum by **optree** for
pytree handling and uses **pydantic** to validate algorithm options.

- {gh}`749` Supports pandas 3 and Python 3.15 and drops Python 3.12. Following
  [SPEC 0](https://scientific-python.org/specs/spec-0000/), the minimum supported
  versions are now Python 3.13, numpy 2.2, scipy 1.15, pandas 2.3 and plotly 6.0. Fixes
  `traceback_report(return_type="dataframe")` and the LaTeX output of
  `estimation_table` with confidence intervals under pandas 3. `pygad` no longer
  ignores `stopping_maxiter`: it runs the smaller of `num_generations` and
  `stopping_maxiter` generations. `nevergrad_bo` is now available if bayes-optim is
  installed; before, optimagic did not detect bayes-optim. The nevergrad optimizers
  return the best evaluated point if nevergrad's recommendation is worse. Before,
  `nevergrad_cmaes` could return a much worse point than it had found, because nevergrad
  restarts CMA-ES whenever one of its stopping criteria is met and only recommends the
  best point of the last restart. `stopping_maxtime` of `nevergrad_cmaes` now ends the
  optimization instead of restarting CMA-ES ({ghuser}`janosg`).
- {gh}`747` Reduces the time it takes to import optimagic from about 2 seconds to about
  0.6 seconds. Dependencies that are only needed for some features (scipy, numba,
  sqlalchemy, plotly.express and joblib) are imported when they are used, the
  validators of algorithm options are built when an algorithm is instantiated for the
  first time and the classes behind `om.algos` are no longer dataclasses. The minimum
  supported version of pydantic is now 2.10 ({ghuser}`janosg`).
- {gh}`746` Modernizes the `fides` wrapper, which now requires `fides>=0.8.2`. Options
  are renamed to stay closer to fides (`hessian_update`, `subspace_solver`,
  `stepback_strategy`, `max_stepback_fraction`, `stopping_maxtime`) and to follow a new
  convention for trust-region options (`trustregion_shrinking_threshold`,
  `trustregion_expansion_threshold`, `trustregion_shrinking_factor`,
  `trustregion_expansion_factor`). The old names are deprecated and will be removed in
  0.7.0. `stepback_strategy="refine"` is new. For problems with bounds, the default of
  `stepback_strategy` will change from `"truncate"` to `"reflect"` in 0.7.0. A new
  tutorial shows how to use the advanced options of fides ({ghuser}`janosg`).
- {gh}`746` Modernizes `nag_dfols` and `nag_pybobyqa`, which now require
  `DFO-LS>=1.6.5` and `Py-BOBYQA>=1.5.0`. Options that belong together are bundled in
  option groups that mirror the solvers (`init_options`, `trustregion_options`,
  `slow_progress_options`, `interpolation_options`, `regression_options`,
  `growing_options`). Restarts are switched on with `restarts=True` or configured with
  an instance of the restart options, noisy functions are declared with `noisy=True`
  or with an instance of `NagNoiseOptions`, and all options of the solvers that
  optimagic can serve are available. The old option names are deprecated and will be
  removed in 0.7.0 ({ghuser}`janosg`).
- {gh}`746` Fixes several bugs in `nag_dfols` and `nag_pybobyqa`: `n_evals_per_point`
  (formerly `noise_n_evals_per_point`) could not be used, `n_fun_evals` counted points
  instead of evaluations or was missing, `stopping_maxfun` was ignored by
  `nag_pybobyqa`, `n_iterations` was one too low and some options were never passed
  to the solvers. Options the solvers reject now raise an `InvalidAlgoOptionError`.
  `fides` now reports `status`, `n_fun_evals` and `n_jac_evals` ({ghuser}`janosg`).
- {gh}`746` Adds detailed wrapper tests, which run in the CI jobs of the libraries for
  every pull request and once a month against the newest releases of the wrapped
  libraries. The guides on adding and documenting optimizers describe the new
  standards for wrappers, and a `wrap-optimizer` skill guides coding agents through
  them ({ghuser}`janosg`).
- {gh}`743` Removes all code that was deprecated for removal in version `0.6.0`. The
  removed functionality is listed under breaking changes below. The contributor guide
  now describes the deprecation policy. For future deprecations of algorithm options,
  the `mark.deprecated_options` decorator keeps old option names working with a
  `FutureWarning`, and related options can be bundled in validated option groups
  ({ghuser}`janosg`).
- {gh}`742` Ignores infinite or NaN entries of user provided derivatives if they belong
  to fixed parameters. Before, they made the optimization fail. This also holds for
  derivatives of nonlinear constraints and for the `jacobian` in `estimate_ml` and
  `estimate_msm`, where they turned all standard errors into NaN ({ghuser}`janosg`).
- {gh}`739` Fixes `tao_pounders` ignoring `convergence_gtol_abs`,
  `convergence_gtol_rel` and `convergence_gtol_scaled`. Reaching `stopping_maxiter` is
  now reported as unsuccessful with the message "maxits reached" instead of as
  successful with "user defined" ({ghuser}`janosg`).
- {gh}`727` Raises an `InvalidFunctionError` if the objective function or a user
  provided derivative is not finite at the start params. The error message lists the
  paths of the non-finite entries ({ghuser}`janosg`).
- {gh}`727` Derivative-free algorithms no longer evaluate `jac` and `fun_and_jac` at the
  start params. `fun_and_jac` is only evaluated once at the start params if `fun` is
  derived from it ({ghuser}`janosg`).
- {gh}`727` Fixes keyword arguments that were not passed to both the objective and the
  derivative if `fun` is derived from `fun_and_jac`, i.e. if only `fun_and_jac` is
  provided or `jac=True`. It is now enough to provide either `fun_kwargs` or
  `fun_and_jac_kwargs` ({ghuser}`janosg`).
- {gh}`697` Adds experimental support for SciPy-style `callback(xk)` in `minimize` and
  `maximize`. The callback is called after each objective evaluation; its behavior might
  change in upcoming releases ({ghuser}`Pragati5-DEBUG`).
- {gh}`696` Uses pydantic to validate algorithm options, `AlgoInfo` and
  `InternalOptimizeResult`. Options of algorithms defined in modules with
  `from __future__ import annotations` and options of previously unvalidated types
  (e.g. unions, Literals, optional types) are now validated. Fractional floats for
  integer options raise instead of being silently truncated ({ghuser}`janosg`).
- {gh}`693` Adds an explanation page on problem types (`AggregationLevel`)
  ({ghuser}`Pragati5-DEBUG`).
- {gh}`684` Adds a user-suppliable `batch_evaluator` argument to `minimize` and
  `maximize` ({ghuser}`hmgaudecker`).
- {gh}`679` Replaces pybaum by optree for all pytree operations. `get_registry` is
  removed; extended pytree handling is selected via a `namespace` argument instead
  ({ghuser}`abelaba`).

### Breaking changes

Everything that was deprecated in version `0.5.0` (or later) is removed:

- The arguments `criterion`, `criterion_kwargs`, `derivative`, `derivative_kwargs`,
  `criterion_and_derivative` and `criterion_and_derivative_kwargs` of `maximize` and
  `minimize`. Use `fun`, `fun_kwargs`, `jac`, `jac_kwargs`, `fun_and_jac` and
  `fun_and_jac_kwargs` instead.
- The arguments `lower_bounds` and `upper_bounds` of `maximize`, `minimize`,
  `first_derivative`, `second_derivative`, `estimate_ml`, `estimate_msm`, `slice_plot`,
  `slice_plot_3d`, `count_free_params` and `check_constraints` as well as
  `soft_lower_bounds` and `soft_upper_bounds` of `maximize` and `minimize`. Use `bounds`
  instead.
- The arguments `log_options`, `scaling_options` and `multistart_options` of `maximize`
  and `minimize` as well as `log_options` of `estimate_ml` and `estimate_msm`. Pass the
  options to `logging`, `scaling` and `multistart` instead.
- The multistart options `share_optimization`, `convergence_relative_params_tolerance`,
  `optimization_error_handling` and `exploration_error_handling`. Use `stopping_maxopt`,
  `convergence_xtol_rel` and `error_handling` instead.
- The old names of convergence and stopping criteria in `algo_options` (e.g.
  `convergence_relative_criterion_tolerance` or `stopping_max_iterations`) are not
  translated to the new names anymore. Like any option an algorithm does not have, they
  are ignored with a warning.
- Objective functions that return a dictionary with the special keys "value",
  "contributions" and "root_contributions" and dictionaries of derivative functions. Use
  the `mark.least_squares` and `mark.likelihood` decorators and `FunctionValue` objects
  instead. A dictionary with one of the three entries raises an `InvalidFunctionError`
  that explains the new interface. Other dictionaries returned by functions that are
  marked with `mark.least_squares` or `mark.likelihood` are treated as pytrees. The
  three names can therefore not be used for top-level entries of such a dictionary.
- Constraints that are specified as dictionaries, including the selection of parameters
  via `loc`, `locs`, `query` and `queries`. Use the `Constraint` objects instead.
- Richardson extrapolation and the arguments `base_steps`, `step_ratio`, `n_steps`,
  `return_info`, `return_func_value` and `key` of `first_derivative` and
  `second_derivative`. Use `step_size` and `unpacker` instead.
- Dictionary style access to `NumdiffResult`, `MultistartInfo` and `History` as well as
  the attributes `NumdiffResult.func_evals`, `NumdiffResult.derivative_candidates`
  and `History.criterion`.
- The attributes `time` and `runtime` of `History`. Use `start_time` instead. The
  removed attributes were `start_time` minus its first entry. Since version `0.5.2`,
  they warned that they would be deprecated.
- The attributes `criterion`, `start_criterion`, `n_criterion_evaluations` and
  `n_derivative_evaluations` of `OptimizeResult`. Use `fun`, `start_fun`, `n_fun_evals`
  and `n_jac_evals` instead.
- The argument `numdiff_options` of `estimate_ml` and `estimate_msm`. Use
  `jacobian_numdiff_options` and `hessian_numdiff_options` instead.
- The class `OptimizeLogReader`. Use `SQLiteLogReader` instead.
- The argument `make_subplot_kwargs` of `slice_plot`.
- `None` as `batch_evaluator`. Use `"joblib"` instead.
- The copies of optimagic functions in the `estimagic` namespace (e.g.
  `estimagic.minimize`) and the modules `estimagic.utilities` and
  `estimagic.batch_evaluators`. Import them from `optimagic` instead.


## 0.5.4

This release allows **fixed entries in probability constraints**, adds support for
**tranquilo 0.1.1**, and contains a major internal **refactoring of the constraints
pipeline** towards typed constraint objects. The development environment was migrated
from conda/micromamba to **pixi**.

- {gh}`688` Refactors constraint resolution to work on typed constraint objects
  ({ghuser}`janosg`).
- {gh}`687` Converts constraint dictionaries to typed constraint objects during
  processing ({ghuser}`janosg`).
- {gh}`686` Adds characterization tests for the constraint pipeline
  ({ghuser}`janosg`).
- {gh}`683` Allows a `FixedConstraint` pinning selected elements to any value in
  `[0, 1)` (with their sum strictly less than one) to coexist with a
  `ProbabilityConstraint` on the same parameters. The fixed entries are held at their
  values and the remaining free entries are optimised on a simplex summing to
  `1 - sum(fixed values)` ({ghuser}`hmgaudecker`).
- {gh}`678` Fixes grammar in the style guide ({ghuser}`abelaba`).
- {gh}`676` Cleans up pre-commit hooks and switches from pre-commit to prek
  ({ghuser}`timmens`).
- {gh}`674` Migrates the development environment from conda/micromamba to pixi
  ({ghuser}`timmens`).
- {gh}`671` Updates the README ({ghuser}`timmens`).
- {gh}`661` Adds support for tranquilo 0.1.1 ({ghuser}`timmens`).


## 0.5.3

This release introduces **multi-backend plotting** with support for matplotlib, bokeh,
and altair backends (in addition to the existing plotly backend), **3D visualizations**
of optimization problems, and several **new optimizer libraries** including PySwarms,
PyGAD, and gradient-free-optimizers. It also adds **lazy loading** for optional
dependencies to improve import times. Many contributions in this release were made by
Google Summer of Code (GSoC) 2025 contributors.

- {gh}`665` Skips nag_dfols tests when DFO-LS is not installed ({ghuser}`Swayam-maurya`).
- {gh}`664` Adds `from __future__ import annotations` to constraints.py to fix
  annotations issue with Python 3.13 and NumPy 2.4 ({ghuser}`timmens`).
- {gh}`660` Renames the `bayes_opt` parameter `n_iter` to `stopping_maxiter`
  ({ghuser}`spline2hg`).
- {gh}`659` Removes `None` as a valid option for `stopping_criterion` in
  `convergence_plot` and updates the docstring ({ghuser}`szd5654125`).
- {gh}`658` Enhances documentation and minor fixes in backend plotting
  ({ghuser}`r3kste`).
- {gh}`654` Implements the altair plotting backend ({ghuser}`r3kste`).
- {gh}`653` Adds `llms.txt` and `llms-full.txt` to documentation
  ({ghuser}`mostafafaheem`).
- {gh}`652` Implements the bokeh plotting backend ({ghuser}`r3kste`).
- {gh}`649` Implements backend plotting for `slice_plot` ({ghuser}`r3kste`).
- {gh}`647` Implements backend plotting for `convergence_plot` ({ghuser}`r3kste`).
- {gh}`645` Implements backend plotting for `profile_plot` ({ghuser}`r3kste`).
- {gh}`644` Adds a how-to guide for changing plotting backends ({ghuser}`r3kste`).
- {gh}`643` Skips doctest that fails due to negative signed zero handling
  ({ghuser}`r3kste`).
- {gh}`641` Implements backend plotting for `params_plot` ({ghuser}`r3kste`).
- {gh}`639` Adds optimizers from PySwarms ({ghuser}`spline2hg`).
- {gh}`637` Adds note about `__future__` import ({ghuser}`spline2hg`).
- {gh}`636` Wraps population-based optimizers from gradient-free-optimizers
  ({ghuser}`gauravmanmode`).
- {gh}`633` Migrates bayesian-optimizer docs to new documentation style
  ({ghuser}`spline2hg`).
- {gh}`632` Migrates nevergrad optimizers to new documentation style
  ({ghuser}`gauravmanmode`).
- {gh}`631` Migrates iminuit docs to new documentation style ({ghuser}`spline2hg`).
- {gh}`624` Wraps local optimizers from gradient-free-optimizers
  ({ghuser}`gauravmanmode`).
- {gh}`621` Implements lazy loading for optional dependencies ({ghuser}`spline2hg`).
- {gh}`619` Adopts the NumFOCUS code of conduct ({ghuser}`timmens`).
- {gh}`616` Adds optimizers from PyGAD ({ghuser}`spline2hg`).
- {gh}`600` Separates data preparation and plotting for `criterion_plot()`
  ({ghuser}`r3kste`).
- {gh}`599` Implements the matplotlib backend for `criterion_plot()` ({ghuser}`r3kste`).
- {gh}`581` Adds 3D visualizations of optimization problems ({ghuser}`shammeer-s`).
- {gh}`554` Improves documentation of algorithm options ({ghuser}`janosg`).


## 0.5.2

This minor release adds support for two additional optimizer libraries:

- [Nevergrad](https://github.com/facebookresearch/nevergrad): A library for
  gradient-free optimization developed by Facebook Research.
- [Bayesian
  Optimization](https://github.com/bayesian-optimization/BayesianOptimization): A
  library for constrained bayesian global optimization with Gaussian processes.

In addition, this release includes several bug fixes and improvements to the
documentation. Many contributions in this release were made by Google Summer of Code
(GSoC) 2025 applicants, with @gauravmanmode and @spline2hg being the accepted
contributors.

- {gh}`620` Uses interactive plotly figures in documentation ({ghuser}`timmens`).
- {gh}`618` Improves bounds processing when no bounds are specified ({ghuser}`timmens`).
- {gh}`615` Adds pre-commit hook that checks mypy version consistency ({ghuser}`timmens`).
- {gh}`613` Exposes converter functionality ({ghuser}`spline2hg`).
- {gh}`612` Fixes results processing to work with new cobyla optimizer ({ghuser}`janosg`).
- {gh}`610` Adds `needs_bounds` and `supports_infinite_bounds` fields to algorithm info ({ghuser}`gauravmanmode`).
- {gh}`608` Adds support for plotly >= 6 ({ghuser}`hmgaudecker`, {ghuser}`timmens`).
- {gh}`607` Returns `run_explorations` results in a dataclass ({ghuser}`r3kste`).
- {gh}`605` Enhances batch evaluator checking and processing, introduces the internal
  `BatchEvaluatorLiteral` literal, and updates CHANGES.md ({ghuser}`janosg`,
  {ghuser}`timmens`).
- {gh}`602` Adds optimizer wrapper for bayesian-optimization package ({ghuser}`spline2hg`).
- {gh}`601` Updates pre-commit hooks and fixes mypy issues ({ghuser}`janosg`).
- {gh}`598` Fixes and adds links to GitHub in the documentation ({ghuser}`hamogu`).
- {gh}`594` Refines newly added optimizer wrappers ({ghuser}`janosg`).
- {gh}`591` Adds multiple optimizers from the nevergrad package ({ghuser}`gauravmanmode`).
- {gh}`589` Rewrites the algorithm selection pre-commit hook in pure Python to address
  issues with bash scripts on Windows ({ghuser}`timmens`).
- {gh}`586` and {gh}`592` Ensure the SciPy `disp` parameter is exposed for the following
  SciPy algorithms: slsqp, neldermead, powell, conjugate_gradient, newton_cg, cobyla,
  truncated_newton, trust_constr ({ghuser}`sefmef`, {ghuser}`TimBerti`).
- {gh}`585` Exposes all parameters of [SciPy's
  BFGS](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-bfgs.html)
  optimizer in optimagic ({ghuser}`TimBerti`).
- {gh}`582` Adds support for handling infinite gradients during optimization
  ({ghuser}`Aziz-Shameem`).
- {gh}`579` Implements a wrapper for the PSO optimizer from the
  [nevergrad](https://github.com/facebookresearch/nevergrad) package ({ghuser}`r3kste`).
- {gh}`578` Integrates the `intersphinx-registry` package into the documentation for
  automatic linking to up-to-date external documentation
  ({ghuser}`Schefflera-Arboricola`).
- {gh}`576` Wraps oneplusone optimizer from nevergrad ({ghuser}`gauravmanmode`, {ghuser}`gulshan-123`).
- {gh}`572` and {gh}`573` Fix bugs in error handling for parameter selector processing
  and constraints checking ({ghuser}`hmgaudecker`).
- {gh}`570` Adds a how-to guide for adding algorithms to optimagic and improves internal
  documentation ({ghuser}`janosg`).
- {gh}`569` Implements a threading batch evaluator ({ghuser}`spline2hg`).
- {gh}`568` Introduces an initial wrapper for the migrad optimizer from the
  [iminuit](https://github.com/scikit-hep/iminuit) package ({ghuser}`spline2hg`).
- {gh}`567` Makes the `fun` argument optional when `fun_and_jac` is provided
  ({ghuser}`gauravmanmode`).
- {gh}`563` Fixes a bug in input harmonization for history plotting
  ({ghuser}`gauravmanmode`).
- {gh}`552` Refactors and extends the `History` class, removing the internal
  `HistoryArrays` class ({ghuser}`timmens`).
- {gh}`485` Adds bootstrap weights functionality ({ghuser}`alanlujan91`).


## 0.5.1

This is a minor release that introduces the new algorithm selection tool and several
small improvements.

To learn more about the algorithm selection feature check out the following resources:

- [How to specify and configure algorithms](https://optimagic.readthedocs.io/en/latest/how_to/how_to_specify_algorithm_and_algo_options.html)
- [How to select local optimizers](https://optimagic.readthedocs.io/en/latest/how_to/how_to_algorithm_selection.html)

- {gh}`549` Add support for Python 3.13 ({ghuser}`timmens`)
- {gh}`550` and {gh}`534` implement the new algorithm selection tool ({ghuser}`janosg`)
- {gh}`548` and {gh}`531` improve the documentation ({ghuser}`ChristianZimpelmann`)
- {gh}`544` Adjusts the results processing of the nag optimizers to be compatible
  with the latest releases ({ghuser}`timmens`)
- {gh}`543` Adds support for numpy 2.x ({ghuser}`timmens`)
- {gh}`536` Adds a how-to guide for choosing local optimizers ({ghuser}`mpetrosian`)
- {gh}`535` Allows algorithm classes and instances in estimation functions
  ({ghuser}`timmens`)
- {gh}`532` Makes several small improvements to the documentation.

## 0.5.0

This is a major release with several breaking changes and deprecations. In this
release we started implementing two major enhancement proposals and renamed the package
from estimagic to optimagic (while keeping the `estimagic` namespace for the estimation
capabilities).

- [EP-02: Static typing](https://estimagic.org/en/latest/development/ep-02-typing.html)
- [EP-03: Alignment with SciPy](https://estimagic.org/en/latest/development/ep-03-alignment.html)

The implementation of the two enhancement proposals is not complete and will likely
take until version `0.6.0`. However, all breaking changes and deprecations (with the
exception of a minor change in benchmarking) are already implemented such that updating
to version `0.5.0` is future proof.

- {gh}`500` removes the dashboard, the support for simopt optimizers and the
  `derivative_plot` ({ghuser}`janosg`)
- {gh}`502` renames estimagic to optimagic ({ghuser}`janosg`)
- {gh}`504` aligns `maximize` and `minimize` more closely with scipy. All related
  deprecations and breaking changes are listed below. As a result, scipy code that uses
  minimize with the arguments `x0`, `fun`, `jac` and `method` will run without changes
  in optimagic. Similarly, to `OptimizeResult` gets some aliases so it behaves more
  like SciPy's.
- {gh}`506` introduces the new `Bounds` object and deprecates `lower_bounds`,
  `upper_bounds`, `soft_lower_bounds` and `soft_upper_bounds` ({ghuser}`janosg`)
- {gh}`507` updates the infrastructure so we can make parallel releases under the names
  `optimagic` and `estimagic` ({ghuser}`timmens`)
- {gh}`508` introduces the new `ScalingOptions` object and deprecates the
  `scaling_options` argument of `maximize` and `minimize` ({ghuser}`timmens`)
- {gh}`512` implements the new interface for objective functions and derivatives
  ({ghuser}`janosg`)
- {gh}`513` implements the new `optimagic.MultistartOptions` object and deprecates the
  `multistart_options` argument of `maximize` and `minimize` ({ghuser}`timmens`)
- {gh}`514` and {gh}`516` introduce the `NumdiffResult` object that is returned from
  `first_derivative` and `second_derivative`. It also fixes several bugs in the
  pytree handling in `first_derivative` and `second_derivative` and deprecates
  Richardson Extrapolation and the `key` ({ghuser}`timmens`)
- {gh}`517` introduces the new `NumdiffOptions` object for configuring numerical
  differentiation during optimization or estimation ({ghuser}`timmens`)
- {gh}`519` rewrites the logging code and introduces new `LogOptions` objects
  ({ghuser}`schroedk`)
- {gh}`521` introduces the new internal algorithm interface.
  ({ghuser}`janosg` and {ghuser}`mpetrosian`)
- {gh}`522` introduces the new `Constraint` objects and deprecates passing
  dictionaries or lists of dictionaries as constraints ({ghuser}`timmens`)


### Breaking changes

- When providing a path for the argument `logging` of the functions
  `maximize` and `minimize` and the file already exists, the default
  behavior is to raise an error now. Replacement or extension
  of an existing file must be explicitly configured.
- The argument `if_table_exists` in `log_options` has no effect anymore and a
  corresponding warning is raised.
- `OptimizeResult.history` is now a `optimagic.History` object instead of a
  dictionary. Dictionary style access is implemented but deprecated. Other dictionary
  methods might not work.
- The result of `first_derivative` and `second_derivative` is now a
  `optimagic.NumdiffResult` object instead of a dictionary. Dictionary style access is
  implemented but other dictionary methods might not work.
- The dashboard is removed
- The `derivative_plot` is removed.
- Optimizers from Simopt are removed.
- Passing callables with the old internal algorithm interface as `algorithm` to
  `minimize` and `maximize` is not supported anymore. Use the new
  `Algorithm` objects instead. For examples see: https://tinyurl.com/24a5cner


### Deprecations

- The `criterion` argument of `maximize` and `minimize` is renamed to `fun` (as in
  SciPy).
- The `derivative` argument of `maximize` and `minimize` is renamed to `jac` (as
  in SciPy)
- The `criterion_and_derivative` argument of `maximize` and `minimize` is renamed
  to `fun_and_jac` to align it with the other names.
- The `criterion_kwargs` argument of `maximize` and `minimize` is renamed to
  `fun_kwargs` to align it with the other names.
- The `derivative_kwargs` argument of `maximize` and `minimize` is renamed to
  `jac_kwargs` to align it with the other names.
- The `criterion_and_derivative_kwargs` argument of `maximize` and `minimize` is
  renamed to `fun_and_jac_kwargs` to align it with the other names.
- Algorithm specific convergence and stopping criteria are renamed to align them more
  with NlOpt and SciPy names.
    - `convergence_relative_criterion_tolerance` -> `convergence_ftol_rel`
    - `convergence_absolute_criterion_tolerance` -> `convergence_ftol_abs`
    - `convergence_relative_params_tolerance` -> `convergence_xtol_rel`
    - `convergence_absolute_params_tolerance` -> `convergence_xtol_abs`
    - `convergence_relative_gradient_tolerance` -> `convergence_gtol_rel`
    - `convergence_absolute_gradient_tolerance` -> `convergence_gtol_abs`
    - `convergence_scaled_gradient_tolerance` -> `convergence_gtol_scaled`
    - `stopping_max_criterion_evaluations` -> `stopping_maxfun`
    - `stopping_max_iterations` -> `stopping_maxiter`
- The arguments `lower_bounds`, `upper_bounds`, `soft_lower_bounds` and
  `soft_upper_bounds` are deprecated and replaced by `optimagic.Bounds`. This affects
  `maximize`, `minimize`, `estimate_ml`, `estimate_msm`, `slice_plot` and several
  other functions.
- The `log_options` argument of `minimize` and `maximize` is deprecated. Instead,
  `LogOptions` objects can be passed under the `logging` argument.
- The class `OptimizeLogReader` is deprecated and redirects to
  `SQLiteLogReader`.
- The `scaling_options` argument of `maximize` and `minimize` is deprecated. Instead a
  `ScalingOptions` object can be passed under the `scaling` argument that was previously
  just a bool.
- Objective functions that return a dictionary with the special keys "value",
  "contributions" and "root_contributions" are deprecated. Instead, likelihood and
  least-squares functions are marked with a `mark.likelihood` or `mark.least_squares`
  decorator. There is a detailed how-to guide that shows the new behavior. This affects
  `maximize`, `minimize`, `slice_plot` and other functions that work with objective
  functions.
- The `multistart_options` argument of `minimize` and `maximize` is deprecated. Instead,
  a `MultistartOptions` object can be passed under the `multistart` argument.
- Richardson Extrapolation is deprecated in `first_derivative` and `second_derivative`
- The `key` argument is deprecated in `first_derivative` and `second_derivative`
- Passing dictionaries or lists of dictionaries as `constraints` to `maximize` or
  `minimize` is deprecated. Use the new `Constraint` objects instead.

## 0.4.7

This release contains minor improvements and bug fixes. It is the last release before
the package will be renamed to optimagic and two large enhancement proposals will be
implemented.

- {gh}`490` adds the attribute `optimize_result` to the `MomentsResult` class
  ({ghuser}`timmens`)
- {gh}`483` fixes a bug in the handling of keyword arguments in `bootstrap`
  ({ghuser}`alanlujan91`)
- {gh}`477` allows to use an identity weighting matrix in MSM estimation
  ({ghuser}`sidd3888`)
- {gh}`473` fixes a bug where bootstrap keyword arguments were ignored
  `get_moments_cov` ({ghuser}`timmens`)
- {gh}`467`, {gh}`478`, {gh}`479` and {gh}`480` improve the documentation
  ({ghuser}`mpetrosian`, {ghuser}`segsell`, and {ghuser}`timmens`)


## 0.4.6

This release drastically improves the optimizer benchmarking capabilities, especially
with noisy functions and parallel optimizers. It makes tranquilo and numba optional
dependencies and is the first version of estimagic to be compatible with Python
3.11.


- {gh}`464` Makes tranquilo and numba optional dependencies ({ghuser}`janosg`)
- {gh}`461` Updates docstrings for procss_benchmark_results ({ghuser}`segsell`)
- {gh}`460` Fixes several bugs in the processing of benchmark results with noisy
  functions ({ghuser}`janosg`)
- {gh}`459` Prepares benchmarking functionality for parallel optimizers
  ({ghuser}`mpetrosian` and {ghuser}`janosg`)
- {gh}`457` Removes some unused files ({ghuser}`segsell`)
- {gh}`455` Improves a local pre-commit hook ({ghuser}`ChristianZimpelmann`)


## 0.4.5

- {gh}`379` Improves the estimation table ({ghuser}`ChristianZimpelmann`)
- {gh}`445` fixes line endings in local pre-commit hook ({ghuser}`ChristianZimpelmann`)
- {gh}`443`, {gh}`444`, {gh}`445`, {gh}`446`, {gh}`448` and {gh}`449` are a major
  refactoring of tranquilo ({ghuser}`timmens` and {ghuser}`janosg`)
- {gh}`441` Adds an aggregated convergence plot for benchmarks ({ghuser}`mpetrosian`)
- {gh}`435` Completes the cartis-roberts benchmark set ({ghuser}`segsell`)

## 0.4.4

- {gh}`437` removes fuzzywuzzy as dependency ({ghuser}`aidatak97`)
- {gh}`432` makes logging compatible with sqlalchemy 2.x ({ghuser}`janosg`)
- {gh}`430` refactors the getter functions in Tranquilo ({ghuser}`janosg`)
- {gh}`427` improves pre-commit setup ({ghuser}`timmens` and {ghuser}`hmgaudecker`)
- {gh}`425` improves handling of notebooks in documentation ({ghuser}`baharcos`)
- {gh}`423` and {gh}`399` add code to calculate poisdeness constants ({ghuser}`segsell`)
- {gh}`420` improve CI infrastructure ({ghuser}`hmgaudecker`, {ghuser}`janosg`)
- {gh}`407` adds global optimizers from scipy ({ghuser}`baharcos`)

## 0.4.3

- {gh}`416` improves documentation and packaging ({ghuser}`janosg`)

## 0.4.2

- {gh}`412` Improves the output of the fides optimizer among other small changes
  ({ghuser}`janosg`)
- {gh}`411` Fixes a bug in multistart optimizations with least squares optimizers.
  See {gh}`410` for details ({ghuser}`janosg`)
- {gh}`404` speeds up the gqtpar subsolver ({ghuser}`mpetrosian` )
- {gh}`400` refactors subsolvers ({ghuser}`mpetrosian`)
- {gh}`398`, {gh}`397`, {gh}`395`, {gh}`390`, {gh}`389`, {gh}`388` continue with the
  implementation of tranquilo ({ghuser}`segsell`, {ghuser}`timmens`,
  {ghuser}`mpetrosian`, {ghuser}`janosg`)
- {gh}`391` speeds up the bntr subsolver ({ghuser}`mpetrosian`)


## 0.4.1

- {gh}`307` Adopts a code of condact and governance model
- {gh}`384` Polish documentation ({ghuser}`janosg` and {ghuser}`mpetrosian`)
- {gh}`374` Moves the documentation to MyST ({ghuser}`baharcos`)
- {gh}`365` Adds copybuttos to documentation ({ghuser}`amageh`)
- {gh}`371` Refactors the pounders algorithm ({ghuser}`segsell`)
- {gh}`369` Fixes CI ({ghuser}`janosg`)
- {gh}`367` Fixes the linux environment ({ghuser}`timmens`)
- {gh}`294` Adds the very first experimental version of tranquilo ({ghuser}`janosg`,
  {ghuser}`timmens`, {ghuser}`segsell`, {ghuser}`mpetrosian`)


## 0.4.0

- {gh}`366` Update  ({ghuser}`segsell`)
- {gh}`362` Polish documentation ({ghuser}`segsell`)

## 0.3.4

- {gh}`364` Use local random number generators ({ghuser}`timmens`)
- {gh}`363` Fix pounders test cases ({ghuser}`segsell`)
- {gh}`361` Update estimation code ({ghuser}`timmens`)
- {gh}`360` Update results object documentation ({ghuser}`timmens`)

## 0.3.3

- {gh}`357` Adds jax support ({ghuser}`janosg`)
- {gh}`359` Improves error handling with violated constaints ({ghuser}`timmens`)
- {gh}`358` Improves cartis roberts set of test functions and improves the
  default latex rendering of MultiIndex tables ({ghuser}`mpetrosian`)

## 0.3.2

- {gh}`355` Improves test coverage of contraints processing ({ghuser}`janosg`)
- {gh}`354` Improves test coverage for bounds processing ({ghuser}`timmens`)
- {gh}`353` Improves history plots ({ghuser}`timmens`)
- {gh}`352` Improves scaling and benchmarking ({ghuser}`janosg`)
- {gh}`351` Improves estimation summaries ({ghuser}`timmens`)
- {gh}`350` Allow empty queries or selectors in constraints ({ghuser}`janosg`)

## 0.3.1

- {gh}`349` fixes multiple small bugs and adds test cases for all of them
  ({ghuser}`mpetrosian`, {ghuser}`janosg` and {ghuser}`timmens`)

## 0.3.0

Fist release with pytree support in optimization, estimation and differentiation
and much better result objects in optimization and estimation.

Breaking changes

- New `OptimizeResult` object is returned by `maximize` and `minimize`. This
  breaks all code that expects the old result dictionary. Usage of the new result is
  explained in the getting started tutorial on optimization.
- New internal optimizer interface that can break optimization with custom optimizers
- The inferface of `process_constraints` changed quite drastically. This breaks
  code that used `process_constraints` to get the number of free parameters or check
  if constraints are valid. There are new high level functions
  `estimagic.check_constraints` and `estimagic.count_free_params` instead.
- Some functions from `estimagic.logging.read_log` are removed and replaced by
  `estimagic.OptimizeLogReader`.
- Convenience functions to create namedtuples are removed from `estimagic.utilities`.
- {gh}`346` Add option to use nonlinear constraints ({ghuser}`timmens`)
- {gh}`345` Moves estimation_table to new latex functionality of pandas
  ({ghuser}`mpetrosian`)
- {gh}`344` Adds pytree support to slice_plot ({ghuser}`janosg`)
- {gh}`343` Improves the result object of estimation functions and makes msm estimation
  pytree compatible ({ghuser}`janosg`)
- {gh}`342` Improves default options of the fides optimizer, allows single constraints
  and polishes the documentation ({ghuser}`janosg`)
- {gh}`340` Enables history collection for optimizers that evaluate the criterion
  function in parallel ({ghuser}`janosg`)
- {gh}`339` Incorporates user feedback and polishes the documentation.
- {gh}`338` Improves log reading functions ({ghuser}`janosg`)
- {gh}`336` Adds pytree support to the dashboard ({ghuser}`roecla`).
- {gh}`335` Introduces an `OptimizeResult` object and functionality for history
  plotting ({ghuser}`janosg`).
- {gh}`333` Uses new history collection feature to speed up benchmarking
  ({ghuser}`segsell`).
- {gh}`330` Is a major rewrite of the estimation code ({ghuser}`timmens`).
- {gh}`328` Improves quadratic surrogate solvers used in pounders and tranquilo
  ({ghuser}`segsell`).
- {gh}`326` Improves documentation of numerical derivatives ({ghuser}`timmens`).
- {gh}`325` Improves the slice_plot ({ghuser}`mpetrosian`)
- {gh}`324` Adds ability to collect optimization histories without logging
  ({ghuser}`janosg`).
- {gh}`311` and {gh}`288` rewrite all plotting code in plotly ({ghuser}`timmens`
  and {ghuser}`aidatak97`).
- {gh}`306` improves quadratic surrogate solvers used in pounders and tranquilo
  ({ghuser}`segsell`).
- {gh}`305` allows pytrees during optimization and rewrites large parts of the
  constraints processing ({ghuser}`janosg`).
- {gh}`303` introduces a new optimizer interface that makes it easier to add optimizers
  and makes it possible to access optimizer specific information outside of the
  intrenal_criterion_and_derivative ({ghuser}`janosg` and {ghuser}`roecla`).

## 0.2.5

- {gh}`302` Drastically improves error handling during optimization ({ghuser}`janosg`).

## 0.2.4

- {gh}`304` Removes the chaospy dependency ({ghuser}`segsell`).

## 0.2.3

- {gh}`295` Fixes a small bug in estimation_table ({ghuser}`mpetrosian`).
- {gh}`286` Adds pytree support for first and second derivative ({ghuser}`timmens`).
- {gh}`285` Allows to use estimation functions with external optimization
  ({ghuser}`janosg`).
- {gh}`283` Adds fast solvers for quadratic trustregion subproblems ({ghuser}`segsell`).
- {gh}`282` Vastly improves estimation tables ({ghuser}`mpetrosian`).
- {gh}`281` Adds some tools to work with pytrees ({ghuser}`janosg`
  and {ghuser}`timmens`).
- {gh}`278` adds Estimagic Enhancement Proposal 1 for the use of Pytrees in Estimagic
  ({ghuser}`janosg`)

## 0.2.2

- {gh}`276` Add parallel Nelder-Mead algorithm by {ghuser}`jacekb95`
- {gh}`267` Update fides by {ghuser}`roecla`
- {gh}`265` Refactor pounders algorithm by {ghuser}`segsell` and {ghuser}`janosg`.
- {gh}`261` Add pure Python pounders algorithm by {ghuser}`segsell`.

## 0.2.1

- {gh}`260` Update MSM and ML notebooks by {ghuser}`timmens`.
- {gh}`259` Several small fixes and improvements by {ghuser}`janosg` and
  {ghuser}`roecla`.

## 0.2.0

Add a lot of new functionality with a few minor breaking changes. We have more
optimizers, better error handling, bootstrap and inference for method of simulated
moments. The breaking changes are:
\- logging is disabled by default during optimization.
\- the log_option "if_exists" was renamed to "if_table_exists"
\- The comparison plot function is removed.
\- first_derivative now returns a dictionary, independent of arguments.
\- structure of the logging database has changed
\- there is an additional boolean flag named `scaling` in minimize and maximize

- {gh}`251` Allows the loading, running and visualization of benchmarks
  ({ghuser}`janosg`, {ghuser}`mpetrosian` and {ghuser}`roecla`)
- {gh}`196` Adds support for multistart optimizations ({ghuser}`asouther4` and
  {ghuser}`janosg`)
- {gh}`248` Adds the fides optimizer ({ghuser}`roecla`)
- {gh}`146` Adds `estimate_ml` functionality ({ghuser}`janosg`, {ghuser}`LuisCald`
  and {ghuser}`s6soverd`).
- {gh}`235` Improves the documentation ({ghuser}`roecla`)
- {gh}`216` Adds the ipopt optimizer ({ghuser}`roecla`)
- {gh}`215` Adds optimizers from the pygmo library ({ghuser}`roecla` and
  {ghuser}`janosg`)
- {gh}`212` Adds optimizers from the nlopt library ({ghuser}`mpetrosian`)
- {gh}`228` Restructures testing and makes changes to log_options.
- {gh}`149` Adds `estimate_msm` functionality ({ghuser}`janosg` and {ghuser}`loikein`)
- {gh}`219` Several enhancements by ({ghuser}`tobiasraabe`)
- {gh}`218` Improve documentation by ({ghuser}`sofyaakimova`) and ({ghuser}`effieHan`)
- {gh}`214` Fix bug with overlapping "fixed" and "linear" constraints ({ghuser}`janosg`)
- {gh}`211` Improve error handling of log reading functions by ({ghuser}`janosg`)
- {gh}`210` Automatically drop empty constraints by ({ghuser}`janosg`)
- {gh}`192` Add option to scale optimization problems by ({ghuser}`janosg`)
- {gh}`202` Refactoring of bootstrap code ({ghuser}`janosg`)
- {gh}`148` Add bootstrap functionality ({ghuser}`RobinMusolff`)
- {gh}`208` Several small improvements ({ghuser}`janosg`)
- {gh}`206` Improve latex and html tables ({ghuser}`mpetrosian`)
- {gh}`205` Add scipy's least squares optimizers (based on {gh}`197` by
  ({ghuser}`yradeva93`)
- {gh}`198` More unit tests for optimizers ({ghuser}`mchandra12`)
- {gh}`200` Plot intermediate outputs of `first_derivative` ({ghuser}`timmens`)

## 0.1.3 - 2021-06-25

- {gh}`195` Illustrate optimizers in documentation ({ghuser}`sofyaakimova`),
  ({ghuser}`effieHan`) and ({ghuser}`janosg`)
- {gh}`201` More stable covariance matrix calculation ({ghuser}`janosg`)
- {gh}`199` Return intermediate outputs of first_derivative ({ghuser}`timmens`)

## 0.1.2 - 2021-02-07

- {gh}`189` Improve documentation and logging ({ghuser}`roecla`)

## 0.1.1 - 2021-01-13

This release greatly expands the set of available optimization algorithms, has a better
and prettier dashboard and improves the documentation.

- {gh}`187` Implement dot notation in algo_options ({ghuser}`roecla`)
- {gh}`183` Improve documentation ({ghuser}`SofiaBadini`)
- {gh}`182` Allow for constraints in likelihood inference ({ghuser}`janosg`)
- {gh}`181` Add DF-OLS optimizer from Numerical Algorithm Group ({ghuser}`roecla`)
- {gh}`180` Add pybobyqa optimizer from Numerical Algorithm Group ({ghuser}`roecla`)
- {gh}`179` Allow base_steps and min_steps to be scalars ({ghuser}`tobiasraabe`)
- {gh}`178` Refactoring of dashboard code ({ghuser}`roecla`)
- {gh}`177` Add stride as a new dashboard argument ({ghuser}`roecla`)
- {gh}`176` Minor fix of plot width in dashboard ({ghuser}`janosg`)
- {gh}`174` Various dashboard improvements ({ghuser}`roecla`)
- {gh}`173` Add new color palettes and use them in dashboard ({ghuser}`janosg`)
- {gh}`172` Add high level log reading functions ({ghuser}`janosg`)

## 0.1.0dev1 - 2020-09-08

This release entails a complete rewrite of the optimization code with many breaking
changes. In particular, some optimizers that were available before are not anymore.
Those will be re-introduced soon. The breaking changes include:

- The database is restructured. The new version simplifies the code,
  makes logging faster and avoids the sql column limit.
- Users can provide closed form derivative and/or criterion_and_derivative where
  the latter one can exploit synergies in the calculation of criterion and derivative.
  This is also compatible with constraints.
- Our own (parallelized) first_derivative function is used to calculate gradients
  during the optimization when no closed form gradients are provided.
- Optimizer options like convergence criteria and optimization results are harmonized
  across optimizers.
- Users can choose from several batch evaluators whenever we parallelize
  (e.g. for parallel optimizations or parallel function evaluations for numerical
  derivatives) or pass in their own batch evaluator function as long as it has a
  compatible interface. The batch evaluator interface also standardizes error handling.
- There is a well defined internal optimizer interface. Users can select the
  pre-implemented optimizers by algorithm="name_of_optimizer" or their own optimizer
  by algorithm=custom_minimize_function
- Optimizers from pygmo and nlopt are no longer supported (will be re-introduced)
- Greatly improved error handling.
- {gh}`169` Add additional dashboard arguments
- {gh}`168` Rename lower and upper to lower_bound and upper_bound
  ({ghuser}`ChristianZimpelmann`)
- {gh}`167` Improve dashboard styling ({ghuser}`roecla`)
- {gh}`166` Re-add POUNDERS from TAO ({ghuser}`tobiasraabe`)
- {gh}`165` Re-add the scipy optimizers with harmonized options ({ghuser}`roecla`)
- {gh}`164` Closed form derivatives for parameter transformations ({ghuser}`timmens`)
- {gh}`163` Complete rewrite of optimization with breaking changes ({ghuser}`janosg`)
- {gh}`162` Improve packaging and relax version constraints ({ghuser}`tobiasraabe`)
- {gh}`160` Generate parameter tables in tex and html ({ghuser}`mpetrosian`)

## 0.0.31 - 2020-06-20

- {gh}`130` Improve wrapping of POUNDERS algorithm ({ghuser}`mo2561057`)
- {gh}`159` Add Richardson Extrapolation to first_derivative ({ghuser}`timmens`)

## 0.0.30 - 2020-04-22

- {gh}`158` allows to specify a gradient in maximize and minimize ({ghuser}`janosg`)

## 0.0.29 - 2020-04-16

- {gh}`154` Version restrictions for pygmo ({ghuser}`janosg`)
- {gh}`153` adds documentation for the CLI ({ghuser}`tobiasraabe`)
- {gh}`152` makes estimagic work with pandas 1.0 ({ghuser}`SofiaBadini`)

## 0.0.28 - 2020-03-17

- {gh}`151` estimagic becomes a noarch package. ({ghuser}`janosg`).
- {gh}`150` adds command line interface to the dashboard ({ghuser}`tobiasraabe`)
