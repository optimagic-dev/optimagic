(how-to-contribute)=

# How to contribute

## 1. Intro

We welcome your ideas and expertise, whether you are getting started with optimagic or
bring years of experience in optimization and scientific software. There are many ways
to contribute, from suggesting features and reporting bugs to improving documentation,
adding tests, and contributing code.

Our preferred starting point for new features and substantial improvements is a
well-developed issue. It helps us understand the need, agree on a design, and plan the
implementation together.

When a well-developed issue leads to a merged change, we credit the issue author as a
contributor in the corresponding [release notes](changes.md), alongside those who
implement the change.

The situations below explain how to get started and which sections of this guide to
read.

- **You would like a new feature.** Describe your use case and the behavior you would
  find helpful. See [Writing an issue](#contributing-issues).
- **You noticed a bug.** Tell us what happened, what you expected, and how to reproduce
  it. See [Writing an issue](#contributing-issues).
- **You want to improve documentation or tests.** Small, focused improvements are
  welcome as pull requests. Follow [Preparing a change](#contributing-preparing) and
  [Opening and updating a pull request](#contributing-prs). For substantial changes,
  start with an issue to agree on the scope and approach.
- **You want to implement an issue or contribute a code improvement.** Small,
  well-defined changes are welcome as pull requests. For larger changes, first agree on
  the scope and approach with the maintainers on the issue. Then follow
  [Preparing a change](#contributing-preparing) and
  [Opening and updating a pull request](#contributing-prs).

If you use AI tools, read [Using AI tools](#contributing-ai) before posting on GitHub.

If you are looking for a starting point, browse our
[issue tracker](https://github.com/optimagic-dev/optimagic/issues) for tasks that
interest you. You can also work through the documentation and examples and suggest ways
to make them clearer or easier to follow.

(contributing-issues)=

## 2. Writing an issue

Search the issue tracker for related discussions first. An existing issue may already
address your question, and additional examples or evidence can help move it forward.
When opening a new issue, choose the template that best fits your contribution.

### Feature requests

Help us understand the problem you want to solve:

- Describe your use case and why the change would help.
- Explain what you currently do and where that approach falls short.
- Describe the behavior you would like, with a small example if useful.

If you have ideas for an API or implementation, include them so we can discuss the
design together.

### Bug reports

Give us enough information to reproduce and investigate the problem:

- A small, runnable example, or clear steps to reproduce the behavior.
- What you expected and what actually happened, including relevant error messages.
- Your optimagic and Python versions, operating system, and relevant dependency
  versions.

### Larger improvements

For substantial changes to code, documentation, or tests, describe the current
limitation, intended outcome, affected area, and proposed scope. Share any approach or
tradeoffs you have considered. Agree on the scope and approach with the maintainers
before starting implementation.

If you use AI tools to prepare or submit an issue, consult
[Using AI tools](#contributing-ai) before posting. Once you are ready to implement an
agreed change, continue with [Preparing a change](#contributing-preparing).

(contributing-preparing)=

## 3. Preparing a change

### Set up your working copy

1. Fork the [repository](https://github.com/optimagic-dev/optimagic/), clone your fork,
   and create a branch for your change. Contributors who already have push access can
   use a branch in the main repository.

1. Install [Pixi](https://github.com/prefix-dev/pixi) for Python environments and
   development tasks, and [prek](https://github.com/j178/prek) for pre-commit checks.
   Prek is installed separately from Pixi.

1. From the repository root, enable the Git hooks:

   ```console
   $ prek install
   ```

Pixi automatically selects the environment for the tasks below and creates it when
needed. Use `-e <environment>` to target a particular test environment. Tasks and
environments are defined in `pyproject.toml`. To discover available commands, run:

```console
$ pixi task list
```

### Follow the relevant guides

- For code and tests, follow the [style guide](styleguide.md).
- For typing and public interfaces, consult [EP-02](ep-02-typing.md).
- For documentation, follow the documentation section of the
  [style guide](styleguide.md).
- If your change renames, removes or changes anything that users rely on, follow the
  [deprecation policy](#contributing-deprecations).

Keep the change focused on its purpose. The current tool configuration is in
`pyproject.toml` and `.pre-commit-config.yaml`.

### Check your change

Run tests for the behavior you changed while iterating. For example:

```console
$ pixi run tests tests/optimagic/optimization/test_optimize.py
```

Include relevant slow tests before opening a PR. For broader checks, use
`pixi run tests-fast`; it excludes slow and JAX tests on every platform. For changes to
shared code used across multiple modules, run the full suite with `pixi run tests`. The
tasks run the tests in parallel on all CPU cores; add `-n 0` to run them in one process,
e.g. to debug with `--pdb`.

Each optimizer library has its own test environment, named after the library's pytest
marker. For example, the nlopt tests run with:

```console
$ pixi run -e tests-nlopt tests --library nlopt
```

`--library nlopt` also selects the nlopt algorithms in tests that loop over all
installed algorithms. It fails if an nlopt algorithm is not available or if one of the
selected tests is skipped. The default environment contains all optimizer libraries that
can be installed together, so `pixi run tests` covers most of them at once.

To declare that a test needs an optimizer library, give it the library's marker, e.g.
`pytestmark = pytest.mark.nlopt` for a whole module. Tests that are parametrized with an
algorithm get the marker of its library automatically. Tests with a library marker are
skipped if the library is not installed, so they need no `skipif`.

For changes affecting typing, run:

```console
$ pixi run ty
```

With hooks enabled, formatting and lint checks run before each commit. Some checks
modify files automatically; review and re-stage those changes before committing again.

### Documentation changes

Build the documentation and inspect the affected pages:

```console
$ pixi run build-docs
```

Open `docs/build/html/index.html` in your browser to view the result. The build executes
notebooks, so allow time for their examples to run.

### Generated code

Changes affecting optimizer definitions, `src/optimagic/algorithms.py`, or `.tools/`
trigger a hook that regenerates `src/optimagic/algorithms.py` from the optimizer
definitions. This hook requires `uv` on your path. Include the regenerated file in your
change.

(contributing-deprecations)=

### Deprecations

Users should be able to update optimagic without their code breaking. A change that can
break user code goes through a deprecation: the old behavior keeps working for a while
and warns that it will be removed. Examples are renaming or removing a function, an
argument, an attribute or an algorithm option, changing a default value, or changing
what a function returns.

**How long deprecated behavior keeps working.** At least until the next minor release.
Something that is deprecated in version 0.6.0 or 0.6.3 can be removed in 0.7.0 at the
earliest. From version 1.0 on, deprecated behavior keeps working until the next major
release: something that is deprecated in 1.2 can be removed in 2.0 at the earliest.

**Warnings.** Deprecated behavior emits a `FutureWarning`, not a `DeprecationWarning`.
Outside of test runners, Python only shows a `DeprecationWarning` if it is triggered by
code in `__main__`, so most users would never see it. The message says what is
deprecated, what to use instead, and in which version the old behavior will be removed,
for example:

> The attribute `old_name` of OptimizeResult is deprecated and will be removed in
> optimagic version 0.7.0. Use the `new_name` attribute instead.

Set `stacklevel` in `warnings.warn` such that the warning points to the line of the
user's code that uses the deprecated behavior.

**Where deprecated code lives.** Deprecated code is kept apart from the rest of the code
base, so that removing it later only means deleting it:

- Deprecated options of algorithms are declared next to the algorithm class. Options
  that are renamed, that move into an option group or whose value has to be converted
  are passed to the `mark.deprecated_options` decorator. A default that is about to
  change is announced with `resolve_changed_default`. The guide on adding optimizers
  {ref}`describes both <wrapper-standards-deprecations>`.

- Everything else is in `src/optimagic/deprecations.py`. Other modules only call
  functions from this module. Each function emits the warning and, if needed, converts
  the old input into the new one. A renamed attribute, for example, stays as a property
  with one line:

  ```python
  @property
  def old_name(self) -> float:
      return deprecations.get_old_name(self.new_name)
  ```

  A renamed public function is defined in `deprecations.py` with the
  `warnings.deprecated` decorator, so that type checkers and editors also mark its use:

  ```python
  @warnings.deprecated(
      "old_name is deprecated and will be removed in optimagic version 0.7.0. "
      "Use new_name instead.",
      category=FutureWarning,
  )
  def old_name(params, algorithm):
      return new_name(params, algorithm)
  ```

In `deprecations.py`, the code is grouped under headings that name the version in which
it was deprecated and the version in which it will be removed. In that version, delete
the code, the lines that call it, and its tests. If the removed behavior could silently
lead to wrong results, raise an error that explains the new interface instead. For
example, an objective function that still returns a dictionary with the entry
`"root_contributions"` raises an error since version 0.6.0.

Add each deprecation to the section "Deprecations" of the release in the
[release notes](changes.md), and each removal to the section "Breaking changes".

**Testing deprecated code.**

- Tests of deprecated behavior are in `tests/optimagic/test_deprecations.py`, under the
  same version headings as the code. Tests of deprecated algorithm options are in the
  wrapper tests of the library, `tests/optimagic/optimizers/test_<library>_wrappers.py`,
  because they need the marker of the library.
- Each test checks the warning with `pytest.warns(FutureWarning, match=...)` and checks
  that the old way gives the same result as the new way.
- All other tests and the documentation use only the new interface. Do not hide
  optimagic's `FutureWarning`s in other tests, for example with
  `warnings.simplefilter("ignore")`; uses of deprecated code that are hidden this way
  only show up when the code is removed and the tests break.

(contributing-prs)=

## 4. Opening and updating a pull request

Prepare a focused PR that makes your change easy to assess:

- Use a descriptive title, select the appropriate base branch, and follow the
  [PR template](https://github.com/optimagic-dev/optimagic/blob/main/.github/PULL_REQUEST_TEMPLATE/pull_request_template.md).
- Explain the problem, your solution, and any remaining work. Link the relevant issue;
  use `Closes #XXXX` when the PR resolves it.
- Describe the checks you ran, their results, and any remaining validation gaps.
- Identify the author of a well-developed issue that led to the change so they can
  receive contributor credit.

If you use AI tools, read [Using AI tools](#contributing-ai) before publishing or
updating the PR. Include the requested description of substantial AI assistance.

Push your branch to your fork, or to the main repository if you have push access, and
open the PR against optimagic. Automated CI checks cover tests, formatting, typing, and
documentation. Monitor the results, investigate failures, and explain any unresolved
limitations.

Request a maintainer review when the PR is ready. Respond to feedback with changes or an
explanation, and keep the description current as the PR develops. A maintainer will
merge the approved change.

(contributing-ai)=

## 5. Using AI tools

We welcome carefully prepared contributions, including AI-written code and text.
Contributors should check what they submit for accuracy and relevance and be able to
explain it. Review generated code and test the behavior it changes, following
[Preparing a change](#contributing-preparing) and the [style guide](styleguide.md).

We ask contributors to briefly describe substantial AI use in their PR, including how
they used the tools and checked the result. The PR template includes a reminder.

We strongly prefer human-written communication on GitHub. You may use AI tools and
agents to help draft issues, PR descriptions, comments, and reviews. You remain
responsible for the accuracy, relevance, and quality of what you post.

Maintainers prioritize relevant, carefully prepared submissions and may close or remove
submissions at their discretion. Feedback is provided as time allows. Repeated
low-quality or unsolicited activity may lead to restrictions on participation.
