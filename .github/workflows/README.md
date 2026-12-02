# GitHub Actions workflows

## CPU CI

The CPU CI and GPU CI workflows start from a `copy-pr-bot` push after `/ok to test`,
not from opening or updating a PR. Use `/ok to test <full-head-SHA>` for a new
revision. Scheduled and post-merge jobs keep their own triggers.

[CPU CI](cpu-ci.yml) gates the selected [Docker image](ci-images/README.md)
and CI helper checks on PRs to `main` or `release/YY.MM`.
[Maven Verify](mvn-verify-check.yml) runs independently when a PR opens,
is updated, or reopens. It does not wait for `/ok to test` or report through the CPU CI gate.

## GPU CI

[GPU CI](gpu-ci.yml) runs on PRs targeting `main` or `release/27.02` and later.
Documentation-only or Skills-only edits skip standalone tests. UT and IT are
selected independently: an isolated ScalaTest suite or pytest case runs on its
assigned shims; a UT-only runner change can require full UT without widening
an unrelated pytest edit. Shared or uncertain changes run all eight standalone
groups. See the [impact rules](gpu-ci/AGENTS.md). The same GPU gate requires
[Databricks](databricks-ci/README.md) when the title includes `[databricks]`
or the Databricks detector selects the change; otherwise it allocates no clusters.
A `[skip ci]` title takes precedence over all three.

The copy-bot push runs standalone UT and IT directly. The trusted Databricks
workflow starts alongside them, without giving the copied branch workspace
credentials. The [GPU CI gate](gpu-ci-result.yml) requires both results.

## Shared dependency caches

[Cache preparation](cache.yml) warms Maven dependencies and standalone IT Spark
archives on relevant pushes to `main` and release branches. A daily check on
`main` also picks up upstream SNAPSHOTs. Databricks smoke tests use the
workspace cache, not the standalone archive cache.
