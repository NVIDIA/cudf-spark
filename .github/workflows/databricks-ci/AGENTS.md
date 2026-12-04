# Maintaining Databricks CI

- [paths.json](paths.json) separates CPU helper-test triggers from cluster
  selection. Both GPU selectors ignore the same [non-workload paths](../gpu-ci/impact-rules.json).
  Reserve `cluster.exclusive_files` for DB-only scripts: editing one
  selects Databricks without requiring standalone tests. Keep credentials in the trusted controller;
  do not execute PR code on the coordinator.
- [runtimes.py](runtimes.py) reads the Scala 2.13 release profiles and the
  corresponding `DatabricksShimVersion` declarations. Use that result for
  scheduling and reporting. For a new shim, also verify the driver
  [build script](../../../jenkins/databricks/build.sh) selects its Maven profile;
  discovery does not add product support.
- [attempts.py](attempts.py) cleans failed attempts before fallback. After passing tests,
  the separate cleanup step reports teardown problems without failing the workload.
  If job names or ownership tags change, update [prior-cleanup.py](prior-cleanup.py)
  and [cleanup-orphans.py](cleanup-orphans.py) together. Never delete an
  unverified cluster or start a replacement after uncertain teardown.
- Keep reusable HTTPS transport under [jenkins/databricks](../../../jenkins/databricks/);
  GitHub selection, attempt reporting and orphan cleanup belong here.
  Both test parts use pre-commit mode. Compare JUnit by runtime and pytest invocation;
  a passing report must not hide an empty or all-skipped one.
  The existing build and test scripts select and cache the Maven and Spark
  distributions in `/dbfs/cached_jars`. Do not duplicate their version list.
- Run `python3 -m unittest discover -s .github/workflows/databricks-ci` and
  `python3 -m unittest discover -s jenkins/databricks/tests -p '*test*.py'` from the repo root.
- [Databricks controller checks](../databricks-controller-check.yml) runs the proposed
  controller on affected PRs without workspace credentials. Its registration replay must
  release one matrix per approval; it does not start clusters.
