# 31. All other existing functions in Rust

**Needs:** [30](pr-30-first-functions-in-rust.md).

## Changes

Move all other existing functions to Rust, as in number 30: the rest of `"more_wild"`
and `"cartis_roberts"`, and the likelihood models from #722. There is one pull request
per set in optimagic-rust. Afterwards, their Python calculations are deleted.

New sets are written in Rust from the beginning, see
[number 23](pr-23-general-benchmark-sets.md) and
[number 24](pr-24-special-benchmark-sets.md). Functions that are derived from others,
such as `SumOfAbsoluteValues`, stay in Python and call the Rust version of the original
function. The same applies to all arguments that add difficulties.

## Files

optimagic-rust. In optimagic, the files with the existing functions, their tests and the
minimum version of optimagic-rust.

## Done when

As for [number 30](pr-30-first-functions-in-rust.md). In addition, no benchmark function
in optimagic contains its own calculations, except for those that are derived from
others.
