# 32. Skill for agents

**Needs:** [25](pr-25-documentation-on-comparing-optimizers.md) and
[29](pr-29-guide-on-developing-algorithms.md).

## Changes

Add the [skill](#ep04-skill), based on the [draft](skill-draft.md), include it in the
package and point to it in `AGENTS.md`. Explain in the documentation how users install
it. Delete the draft.

## Files

`src/optimagic/.agents/skills/optimagic-benchmarking/`, `pyproject.toml`, `AGENTS.md`,
both how-to guides.

## Be careful

- `pyproject.toml` contains `only-packages = true`, which leaves the folder of the skill
  out of the package. Add `artifacts = ["src/optimagic/.agents/**"]` for the source
  distribution and the wheel.
- The skill has to explain when an optimizer has to run again for a different number of
  cores, see the box in the section on [parallel evaluations](#ep04-parallel-costs).

## Done when

Tests run the code examples, check the format of the skill and find it in the built
package. The pull request shows how an agent solved at least five tasks with and without
the skill. In the tasks on developing algorithms, the agent with the skill never loads
test problems without permission.
