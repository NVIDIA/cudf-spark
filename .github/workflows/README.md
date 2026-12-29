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

## Pre-merge issue Roadmap check

[Pre-merge issue Roadmap check](issue-roadmap-check.yml) verifies that every eligible
closing issue linked to an open pull request in `NVIDIA/cudf-spark` has a `Roadmap`
field set. Because release `CHANGELOG` generation relies on the `Roadmap` field of closed
issues, this workflow provides an early pre-merge reminder so missing Roadmaps or invalid
links can be fixed before a PR merges. For action inputs and technical details, see
[NVIDIA/spark-rapids-common/issue-roadmap-check](https://github.com/NVIDIA/spark-rapids-common/tree/main/issue-roadmap-check).

- **Advisory (non-blocking):** This check does not block merging PRs.
- **Read-only on issues:** It never sets or modifies an issue's `Roadmap`;
  it only maintains one sticky PR comment and the `needs-issue-roadmap` PR label.
- **Silent when passing:** If all linked issues are valid and have a `Roadmap` (or the PR
  links no eligible closing issues), no comment is posted and no label is added.

### When it runs

- **Automatic triggers:** Runs on `pull_request_target` for `opened`, `edited`, `reopened`,
  and `ready_for_review` in `NVIDIA/cudf-spark`. PRs with `[bot]` in the title are skipped.
  `synchronize` (pushing new commits) is intentionally omitted because code pushes do not
  change linked issues or Roadmaps.
- **Manual trigger:** Maintainers with repository write access can run the workflow via
  **Actions -> Pre-merge issue Roadmap check -> Run workflow** (`workflow_dispatch`) from
  `main` by providing `pr_number`.

### What it checks

The workflow checks **same-repository** closing issues in `NVIDIA/cudf-spark` only
(cross-repository issues, including transferred issues, are skipped):

- **Default branch (`main`):** Uses GitHub's native linked closing issues (from closing
  keywords such as `Fixes #123`, `Closes #123`, `Resolves #123`, or the PR's
  **Development** sidebar).
- **Non-default base branches (e.g., `release/*`, `gh-pages`):** Combines native links
  with same-repository closing keywords parsed from the PR description (ignoring fenced
  code blocks, inline code, HTML comments, and blockquotes; more than 20 distinct
  same-repository references in the PR body fails the check).

| Condition | Check status | Sticky comment | `needs-issue-roadmap` label |
| --- | --- | --- | --- |
| Valid linked issue has no `Roadmap` set (including `? - Needs Triage` or `COMPLETED` backports) | 🔴 Failed (`missing`) | Created or updated with issue table (`Not set`) and optional `Current target branch version` reference | Added |
| Linked issue is closed as `duplicate` or `not planned`, or has label `wontfix`, `invalid`, `duplicate`, or `question` | 🔴 Failed (`invalid_issue`) | Created or updated with `Invalid link (...)` reason and remediation guidance | Not added (removed if present, unless another valid issue is also missing a Roadmap) |
| All valid linked issues have a `Roadmap`, or the PR has no eligible closing issues | 🟢 Passed (`passed` / `no_issues`) | Silent if none existed; otherwise updated to 🟢 | Removed if present |

### How to resolve a failed check

#### Missing Roadmap (`Not set`)

1. Open the linked issue and set its **`Roadmap`** field (the **`Current target branch
   version`** column shows the target branch's `YY.MM` version as a reference).
2. Click the **Pre-merge issue Roadmap check** link in the sticky comment and click
   **Re-run all jobs** (or **Re-run failed jobs**).
3. Once the workflow completes, refresh the PR page if the sticky comment does not
   update automatically.

> **Note:** Setting the `Roadmap` field and rerunning the workflow (**Re-run** or
> `workflow_dispatch`) require maintainer access. Contributors without access should ask
> a maintainer to update the `Roadmap` and rerun the workflow.

#### Invalid link (`Invalid link (...)`)

- Edit the PR description to link the canonical issue or remove the closing keyword;
  saving the PR description automatically re-triggers the workflow. If the issue was linked
  via the PR's **Development** sidebar, update or remove the link there and rerun the
  workflow manually.
- Alternatively, re-triage the issue (for example, remove `wontfix`, `invalid`,
  `duplicate`, or `question`, or reopen the issue if closed in error) and rerun the
  workflow.

### FAQ

- **What happens if a PR is not linked to an existing issue?**
  The check passes silently (`no_issues`). No comment is posted and no
  `needs-issue-roadmap` label is added. If the PR previously had a reminder comment or
  label (for example, after removing a closing keyword), the comment updates to 🟢 and
  the label is removed.
- **Does a failing check block merging my PR?**
  No. The check is advisory and non-blocking. Maintainers can filter open PRs with the
  `needs-issue-roadmap` label to follow up on missing Roadmaps.
- **Why did the check disappear from the PR's Checks list after I pushed a new commit?**
  Because the workflow intentionally omits `synchronize`. The sticky comment and
  `needs-issue-roadmap` label remain the persistent status indicators, and the sticky
  comment links directly to the workflow run for rerunning.
- **Does the workflow require `Roadmap` to match `Current target branch version`?**
  No. It only verifies that `Roadmap` is non-empty. `Current target branch version`
  (parsed from the target branch's `pom.xml`, or `docs/download.md` on `gh-pages`) is
  shown only as a reference, since an issue may be backported across multiple branches.
- **I updated linked issues in the PR's "Development" sidebar and the check did not rerun. What should I do?**
  GitHub does not emit a `pull_request_target` event for **Development** sidebar edits.
  Click **Re-run** on the workflow, or trigger **Pre-merge issue Roadmap check** manually
  via `workflow_dispatch` from `main` with `pr_number` (this also works after GitHub's
  30-day rerun window).
