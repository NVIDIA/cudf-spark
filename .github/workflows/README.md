# GitHub Actions workflows

## CPU CI

The CPU CI and GPU CI workflows start from a `copy-pr-bot` push after `/ok to test`,
not from opening or updating a PR. Use `/ok to test <full-head-SHA>` for a new
revision. Scheduled and post-merge jobs keep their own triggers.

[CPU CI](cpu-ci.yml) gates the selected [Docker image](ci-images/README.md)
and CI helper checks on PRs to `main` or `release/YY.MM`.
[Maven Verify](mvn-verify-check.yml) runs independently when a PR opens,
is updated, or reopens. It does not wait for `/ok to test` or report through the CPU CI gate.
Its `multi-shim-dist` jobs package the shim jobs' modules into one dist jar per Scala version,
as the nightly build does, so classes at the jar root are checked to be identical across shims.

## GPU CI

[GPU premerge CI](gpu-premerge.yml) runs on PRs targeting `main` and release branches at or above the
[configured minimum](../gpu-ci-suites.json). After verifying the copied PR head and synthetic merge
parents (`[base, head]`), pre-merge selection, Databricks execution, standalone workers, and the
final gate run scripts and configs ([gpu-ci-suites.json](../gpu-ci-suites.json),
[impact-rules.json](gpu-ci/impact-rules.json), and [paths.json](databricks-ci/paths.json)) from the
verified PR `merge` commit so workflow, helper, and rule updates take effect and can be validated
directly in the same PR.
Documentation-only or Skills-only edits skip standalone tests. UT and IT are
selected independently: an isolated ScalaTest suite or pytest case runs on its
assigned shims; a UT-only runner change can require full UT without widening
an unrelated pytest edit. Shared or uncertain changes run all eight standalone
groups. See the [impact rules](gpu-ci/AGENTS.md).

When a `[databricks]` title or a matching path selects [Databricks](databricks-ci/README.md),
the same GPU run requests one batch and reports each runtime and test part as a lane.
The **GPU CI gate** requires every selected standalone and Databricks workload to pass.
Cleanup warnings do not block the gate. If Databricks is not selected, or `[skip ci]`
applies, the GPU run does not request a Databricks batch.

## Shared dependency caches

[Cache preparation](cache.yml) warms Maven dependencies and standalone IT Spark
archives on relevant pushes to `main` and release branches. Release warm-ups
publish from `main` so copied GPU CI branches can restore them. A daily check on
`main` also picks up upstream SNAPSHOTs. Databricks builds and tests use the workspace cache.
