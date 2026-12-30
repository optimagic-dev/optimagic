# 24. Special benchmark sets

**Needs:** [21](pr-21-information-in-benchmark-function.md) and
[27](pr-27-training-validation-test.md).

## Changes

Five separate pull requests for `"global"`, `"likelihood"`, `"undefined_regions"`,
`"simulated_moments"` and `"weakly_identified"`. `"likelihood"` is based on #722. As for
[number 23](pr-23-general-benchmark-sets.md), each one starts with a list for review.
`"global"` adds the copyright notice of COCO.

## Files

One new file per set in `benchmarking/`.

## Done when

As for [number 23](pr-23-general-benchmark-sets.md). The functions in `"global"` are
tested against values from the COCO platform. For own functions, the documentation
explains the difficulty and the known solution is derived or calculated with several
optimizers.
