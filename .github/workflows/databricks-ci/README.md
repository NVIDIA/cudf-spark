# Databricks in GPU CI

GitHub-hosted `ubuntu-latest` runners coordinate the jobs over HTTPS. The
Databricks GPU clusters run the builds and tests alongside standalone UT and IT.
A `[databricks]` title forces Databricks selection (`run=true`) while still
applying path, mode, runtime, and target narrowing rules: pure Python integration
test edits narrow via `gpu-ci/it_impact.affected_cases` (respecting
`cluster.targeted` exclusions and `max_targets`) to `TARGETED`
(`db-<runtime>-targeted`) or `DELTA_LAKE_ONLY` (`db-<runtime>-delta`) with
explicit `targets`; `[databricks]` PRs without a Databricks path match whose
non-empty effective paths are all confined to `cluster.build_only_prefixes` run
`BUILD_ONLY` (`db-<runtime>-build`, build phase only — documentation-only and
workflow-only PRs with `[databricks]` have no effective paths and still select
both test parts); pure Delta Lake changes
(`delta-lake/**` or `@delta_lake`-marked `delta_*_test.py`, excluding shared
helpers such as `delta_lake_utils.py`) narrow to `DELTA_LAKE_ONLY`; single-DBR
shim files (`carryForward=none` on both base and merge) or single-DBR
`delta-lake/delta-spark<shim>/` modules narrow to that DBR; all other selected
changes run both test parts (`CI_PART1`, `CI_PART2`).
`[reduced-it]` changes the tests, not selection (under `[reduced-it]`, targeted
runs accept collected-but-all-skipped targets via `targeted_skipped_ok`);
`[skip ci]` wins. A verified no-impact change needs no cluster.
Each runtime/part job in **GPU CI** runs its own workload and
shows its build and test logs. Failed or missing results block the **GPU CI gate**.

[paths.json](paths.json) separates the CPU helper-test paths from the cluster
selection and narrowing rules (`cluster.include_regex`, `cluster.exclude_regex`,
`cluster.exclusive_files`, `cluster.execution_files`, `cluster.delta_only`,
`cluster.single_runtime`, `cluster.targeted`, and `cluster.build_only_prefixes`). After
bootstrapping PR identity and ordered merge parents (`[base, head]`) from the approved copied
head, pre-merge Databricks selection and cell scripts (and their rules) run from the verified PR
`merge` commit so PR workflow, script, and config changes take effect immediately on
`/ok to test`-approved runs; omitting an optional narrowing section disables only that
optimization (while parse or schema errors fail closed globally to full `CI_PART1`/`CI_PART2`
across all supported DBRs). Post-merge and
scheduled cleanup jobs keep their own trusted branch triggers.

On the driver, the [build script](../../../jenkins/databricks/build.sh) caches the
maven distribution and the [test script](../../../jenkins/databricks/test.sh)
caches the spark distribution in `/dbfs/cached_jars`. Maven resolves project
dependencies on the driver.

The `CI_PART1` build of each runtime in `UNIT_TEST_RUNTIMES` ([workload.py](workload.py),
currently DBR 17.3) also runs the Scala unit tests in `tests/`, as Blossom does.
That build gets `UNIT_TEST_MINUTES` more time, and it fails unless the ScalaTest
JUnit reports show executed cases and no failures.

The [part 2 module list](../../../jenkins/databricks/premerge-part2-modules.txt)
moves whole test files out of part 1 for supervised source premerge runs. Compare
test-phase durations within each runtime when adjusting it. SSH and manual jobs keep their
previous split; upstream smoke and the specialized Databricks passes do not move.

Each admitted runtime/part cell can request **one cluster per attempt**. If the
read-only workspace check fails transiently, the cell can try **aws2**, **aws**,
then **azure3**.
A wrong principal stops the cell. Just before requesting a cluster, the runner
checks that this attempt still owns the current copied revision. Once a create request is sent, a timeout,
capacity error or workload failure does not permit a replacement, even after
confirmed cleanup. Reconcile uncertain creation or teardown by the CI build
tag. An always-run cleanup step reports a warning if it cannot confirm teardown; that warning does
not turn passing tests red. An independent [hourly cleanup](../databricks-cleanup.yml)
rechecks the cluster's CI creator, ownership tags, name, profile and completed
GitHub attempt before deleting it. It leaves active and unrelated clusters alone.
If a run is force-cancelled before a cleanup change lands, a maintainer can
dispatch the same cleanup workflow on the vetted copied ref. Normal PR approvals
do not trigger that sweep.

Use **Re-run failed jobs** on the GPU run. A rescheduled cell can allocate if
GitHub shows it never ran, the attempt recorded that it never requested a
cluster, or a failed or cancelled workload confirmed removal. Passing cells are not repeated. If GitHub omits a
selected cancelled cell, its missing result still blocks the gate.

## Configuration

- The `databricks-ci` environment allows branches `main`, `release/*` and
  `pull-request/*`, not tags. Reserve creation, updates and deletion of copied
  branches for the copy-pr-bot GitHub App. A vetter's `/ok to test <SHA>`
  authorizes that revision, including its workflows, to use this environment.
  Never put workspace tokens in repository or organization secrets.
- Store one secret per workspace as `DATABRICKS_<PROFILE>_TOKEN` (uppercase).
  The environment variable `DATABRICKS_PROFILES_JSON` maps each profile to its HTTPS `host`,
  `driver`, `worker` and dedicated CI `creator_user_name`.
- Use isolated CI Databricks workspaces and compute identities: PR code runs
  on the driver. Do not expose shared production storage, credentials or
  instance permissions there. PR compute must not be able to modify binaries
  shared with trusted workloads. Provide a read-only preseeded cache or an
  isolated CI cache. The runner uses the workspace HTTPS API; no SSH or
  bastion credentials are needed.

While a phase runs, the Actions console names it: `Databricks build still running`
or `Databricks test still running`. After each phase it shows stdout and stderr tails in
collapsed groups. Failed phases also show ungrouped diagnostic excerpts, including
per-case JUnit failure context for Scala unit tests and pytest integration tests. No cloud
credentials are passed to the source under test.
