# Databricks in GPU CI

GitHub-hosted `ubuntu-latest` runners coordinate the jobs over HTTPS. The
Databricks GPU clusters run the builds and tests alongside standalone UT and IT.
A `[databricks]` title or a Databricks path match
selects both test parts for each supported DBR. `[reduced-it]` changes the tests, not
selection; `[skip ci]` wins. A verified no-impact change needs no cluster.
Find databricks results in the [Databricks CI workflow](../databricks-ci.yml) in Actions.
The **GPU CI gate** on the PR covers standalone UT and IT.

[paths.json](paths.json) separates the CPU helper-test paths from the cluster
selection rules. The controller reads the cluster rules from trusted `main`.

Each cell tries **aws2, aws, then azure3**, at most twice per profile. Only
classified infrastructure failures can advance, and only after confirmed
termination and cleanup. Build failures, product-test failures and ambiguous
cluster creation stop the cell. If creation or teardown is unconfirmed,
reconcile the cluster by the CI build tag before retrying. An always-run
cleanup step and the cluster idle timeout are safeguards, not proof of
cleanup after a runner is lost. An independent [hourly cleanup](../databricks-cleanup.yml)
rechecks the cluster's CI creator, ownership tags, name, profile and completed
GitHub attempt before deleting it. It leaves active and unrelated clusters alone.

Use **Re-run failed jobs** in the failed databricks workflow run. If a required cancelled group
is not picked up on a failed-jobs rerun, use **Re-run all jobs**.
If a previous cell's cleanup is unconfirmed, wait for a successful hourly
reconciliation before retrying it.

## Configuration

Provision the protected environment before merging the workflows into `main`.
The cache publisher runs on qualifying pushes and its daily schedule. Hourly
cleanup reports an error if it cannot verify a workspace.

- Use the `databricks-ci` environment. Allow only the branch rules `main` and
  `release/*`; do not allow tags or copied PR branches. Keep workspace tokens
  out of repository and organization secrets.
- Store one token per workspace in that environment: `DATABRICKS_AWS2_TOKEN`,
  `DATABRICKS_AWS_TOKEN` and `DATABRICKS_AZURE3_TOKEN`. Its
  `DATABRICKS_PROFILES_JSON` variable maps each profile to its HTTPS `host`,
  `driver`, `worker` and dedicated CI `creator_user_name`.
- Use isolated CI Databricks workspaces and compute identities: PR code runs
  on the driver. Do not expose shared production storage, credentials or
  instance permissions there. PR compute must not be able to modify binaries
  shared with trusted workloads. Provide a read-only preseeded cache or an
  isolated CI cache. The runner uses the workspace HTTPS API; no SSH or
  bastion credentials are needed.

After each phase, the Actions console shows stdout and stderr tails. Failed
phases also show bounded diagnostic excerpts. No cloud credentials are passed
to the source under test.

Fresh drivers start with prewarmed third-party Maven dependencies when available.
A missing or corrupt seed leaves Maven free to download dependencies normally;
JNI and private SNAPSHOTs are never supplied by this cache.
