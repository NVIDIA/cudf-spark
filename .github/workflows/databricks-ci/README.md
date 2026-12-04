# Databricks in GPU CI

GitHub-hosted `ubuntu-latest` runners coordinate the jobs over HTTPS. The
Databricks GPU clusters run the builds and tests alongside standalone UT and IT.
A `[databricks]` title or a Databricks path match
selects both test parts for each supported DBR. `[reduced-it]` changes the tests, not
selection; `[skip ci]` wins. A verified no-impact change needs no cluster.
For a documentation-only PR, use `[databricks] [reduced-it]` in the title
before requesting `/ok to test` to run reduced Databricks tests without
standalone UT or IT. Open the runtime/part lane in **GPU CI** for its protected
job logs. The wait for a protected runner is separate from the test timeout.
Failed or missing build or test results block the **GPU CI gate**.

[paths.json](paths.json) separates the CPU helper-test paths from the cluster
selection rules. The controller reads the cluster rules from trusted `main`.

On the driver, the [build script](../../../jenkins/databricks/build.sh) caches the
maven distribution and the [test script](../../../jenkins/databricks/test.sh)
caches the spark distribution in `/dbfs/cached_jars`. Maven resolves project
dependencies on the driver.

The [part 2 module list](../../../jenkins/databricks/premerge-part2-modules.txt)
moves whole test files out of part 1 for supervised source premerge runs. Compare
test-phase durations within each runtime when adjusting it. SSH and manual jobs keep their
previous split; upstream smoke and the specialized Databricks passes do not move.

Each cell tries **aws2, aws, then azure3**, at most twice per profile. Only
classified infrastructure failures can advance, and only after confirmed
termination and cleanup. Build failures, product-test failures and ambiguous
cluster creation stop the cell. If creation or teardown is unconfirmed,
reconcile the cluster by the CI build tag before retrying. An always-run
cleanup step reports a warning if it cannot confirm teardown; that warning does
not turn passing tests red. An independent [hourly cleanup](../databricks-cleanup.yml)
rechecks the cluster's CI creator, ownership tags, name, profile and completed
GitHub attempt before deleting it. It leaves active and unrelated clusters alone.

Retry failed jobs in the linked Databricks workflow. If GitHub omits a required
cancelled cell, re-run all jobs there. Once Databricks passes, re-run failed
jobs in the original GPU workflow to refresh the PR checks.
If a previous cell's cleanup is unconfirmed, wait for a successful hourly
reconciliation before retrying it.

## Configuration

Provision the protected environment before merging the workflows into `main`.
Hourly cleanup reports an error if it cannot verify a workspace.

- Use the `databricks-ci` environment. Allow only the branch rules `main` and
  `release/*`; do not allow tags or copied PR branches. Keep workspace tokens
  out of repository and organization secrets.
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
or `Databricks test still running`. After each phase it shows stdout and stderr tails. Failed
phases also show bounded diagnostic excerpts. No cloud credentials are passed
to the source under test.
