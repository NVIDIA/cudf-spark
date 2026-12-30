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

## Issue Roadmap check

[Issue Roadmap check](issue-roadmap-check.yml) validates a PR's closing links and
compares each linked issue's `Roadmap` with the target release. Release `CHANGELOG`
generation relies on the `Roadmap` of closed issues. The check is **advisory** and
never modifies an issue. For action inputs and technical details, see
[NVIDIA/spark-rapids-common/issue-roadmap-check](https://github.com/NVIDIA/spark-rapids-common/tree/main/issue-roadmap-check).

### When it runs

The `pull_request_target` branch filter limits automatic checks to PRs targeting
`main` or `release/*` in `NVIDIA/cudf-spark`. Automatic runs skip PRs with `[bot]` in the title.

- **Pre-merge check:** Runs for open PRs on `opened`, `edited`, `reopened`, and
  `ready_for_review`. Pushing commits (`synchronize`) does not trigger a check.
- **Post-merge check:** Runs a final check for merged PRs on `closed`. Closing a PR
  without merging skips the check.
- **Manual runs (`workflow_dispatch`):** Maintainers with repository write access can
  check open or merged PRs targeting any branch, including PRs with `[bot]` in the title.
  From **Actions → Issue Roadmap check → Run workflow**, select `main` and enter `pr_number`.

### What it checks

The workflow checks only closing issues in `NVIDIA/cudf-spark`. It skips issues in other
repositories, including issues transferred elsewhere.

- On **`main`**, it uses GitHub's native closing links from the PR's **Development**
  sidebar or keywords such as `Fixes #123`, `Closes #123`, and `Resolves #123`.
  If the list is empty just after merge, the action retries once when it finds a
  closing reference in the description or an existing reminder.
- On **other base branches** (such as `release/*`), it combines native links
  with same-repository closing keywords parsed from the PR description. It ignores fenced
  code blocks, inline code, HTML comments, and blockquotes. More than 20 distinct
  same-repository references in the description fail the check.

#### Target version

With `check-version-match: true`, each valid issue's `Roadmap` must match the target
branch's `YY.MM` version.

- For an **open PR**, each run reads the latest commit on the target branch.
- For a **merged PR**, each run reads the first parent of `merge_commit_sha`, so later
  branch updates cannot change the comparison. After a multi-commit rebase, that parent
  can be an earlier commit from the same PR.

The action extracts `YY.MM` from the top-level version in `pom.xml`. The sticky
comment shows this value under **Current target branch version**.

If the branch or file is missing, the version is ambiguous or unreadable, or Python 3
is unavailable for parsing `pom.xml`, the check logs a warning and omits the column.
It still validates links and requires a nonempty `Roadmap`.

### Results and PR labels

Invalid links, missing Roadmaps, and version mismatches all fail the job. The action
lists every problem in one sticky PR comment and reports a single `result`.
`invalid_issue` takes precedence over `missing`, which takes precedence over
`version_mismatch`.

| Result | Condition | Sticky comment |
| --- | --- | --- |
| 🔴 `invalid_issue` | An issue is closed as `duplicate` or `not planned`, or has the label `wontfix`, `invalid`, `duplicate`, or `question`. | `Invalid link (...)` with the reason |
| 🔴 `missing` | A valid issue has no `Roadmap`. | `Not set` |
| 🔴 `version_mismatch` | A nonempty `Roadmap` differs from the target version. | The current value followed by `(version mismatch)` |
| 🟢 `passed` / `no_issues` | All checks pass or there are no eligible closing issues. | Updates an existing comment to 🟢 or stays silent |

The workflow adds `needs-issue-roadmap` to the PR if any valid issue has a missing or
mismatched `Roadmap`, even alongside invalid links. It removes the label otherwise.

The sticky comment records the issue numbers, results, Roadmaps, target version, and
label settings. If a maintainer removes the label manually, reruns, post-merge checks,
and `workflow_dispatch` leave it off while that record still matches. If the record
changes or is missing, the action adds the label again when needed. Removing the
label does not change the check result.

The action returns `skipped` for an ineligible PR or if its state, base branch, or
description changes before it writes feedback. API failures such as HTTP 403 or 5xx
and invalid merge history fail the job with `error`. The action updates the label before
publishing the comment, so a failed label update leaves the previous comment unchanged.

### How to resolve a failed check

#### Missing Roadmap (`Not set`) or version mismatch

Open the linked issue and set its **`Roadmap`** to the intended release. Compare it
with **Current target branch version** when available. Backports, forward-ports, and
follow-ups can reuse an issue across releases. If the mismatch is intentional, a
maintainer can leave the Roadmap unchanged and remove the PR label.

#### Invalid link (`Invalid link (...)`)

- Edit the PR description to link the canonical issue or remove the closing keyword.
  Saving the edit triggers a new run for eligible open PRs. If the issue was linked
  via the PR's **Development** sidebar, update or remove the link there and rerun the
  workflow manually.
- Alternatively, re-triage the issue (for example, remove `wontfix`, `invalid`,
  `duplicate`, or `question`, or reopen the issue if closed in error) and rerun the
  workflow.

#### Rerun the check

> **Note:** Setting the `Roadmap` field and rerunning the workflow (**Re-run** or
> `workflow_dispatch`) require maintainer access. Contributors without access should ask
> a maintainer to update the `Roadmap` and rerun the workflow.

Follow the **Issue Roadmap check** link in the sticky comment and select **Re-run all jobs**
or **Re-run failed jobs**. After merge, rerun the `closed` event's check if available or use
`workflow_dispatch`. Rerunning a pre-merge event on a merged PR skips the check.
Refresh the PR page after the run if the comment does not update automatically.

### FAQ

- **What happens if a PR is not linked to an existing issue?**
  The check passes silently (`no_issues`). No comment is posted and no
  `needs-issue-roadmap` label is added. If the PR previously had a reminder comment or
  label (for example, after removing a closing keyword), the comment updates to 🟢 and
  the label is removed.
- **Does a failing check block merging my PR?**
  No. The check is advisory and non-blocking. Maintainers can filter PRs with the
  `needs-issue-roadmap` label to follow up on missing or mismatched Roadmaps.
- **Why did the check disappear from the PR's Checks list after I pushed a new commit?**
  The workflow omits `synchronize`. The sticky comment links to the last run that
  updated it.
- **Why didn't the check rerun after I changed links in the Development sidebar?**
  Sidebar edits do not trigger `pull_request_target`. Ask a maintainer to rerun the
  check or use `workflow_dispatch` from `main` with `pr_number`. Manual runs also work
  after GitHub's 30-day rerun window.
