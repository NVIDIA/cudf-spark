# Maintaining Scala Unit Tests

- Ordinary leaf `*Suite.scala` files under `tests/src/test/scala/` or
  `tests/src/test/spark*/scala/` need no CI registration.
- **New suite base classes or AutoSparkUT mixins:** Update `scala_suite_bases` or
  `ut_rules.scala_suite_mixins` in
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json) so
  standalone GPU CI can target suites extending them.
- **Special / multi-pass suites or shim dependencies:** If a suite requires
  special JVM/env passes (like `FileCacheIntegrationSuite` or Delta 4.3 shim
  suites) or a shim edit must trigger another configured shim, update
  `ut_rules.full_only_suites` or `ut_rules.shim_dependencies` in
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json).
- **Update & validate CI config in the same PR:** GPU CI selectors read
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json) and
  [gpu-ci-suites.json](../.github/gpu-ci-suites.json) from the PR's verified
  `merge` commit (not `main`), so whenever a PR adds/refactors test roots,
  suite bases/mixins, special suites, or shim assignments, include the
  corresponding impact/workflow config updates and selector unit tests
  (`python3 -m unittest discover -s .github/workflows/databricks-ci`) in the
  **same PR** and validate the resulting lane selection in that PR's GPU CI run.
- **Shim assignments & versioned roots:** If you add a new versioned test root
  prefix or change which Spark shims run in premerge, update
  `ut_rules.versioned_path_prefixes` in
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json) and
  [gpu-ci-suites.json](../.github/gpu-ci-suites.json) in the same PR. When
  migrating Scala 2.12
  tests from Spark 3.3.0 to 3.4.0, also update the GHA GPU CI default shim in
  [gpu-ci-suites.json](../.github/gpu-ci-suites.json) and
  [releases.json](../.github/actions/spark-archive-cache/releases.json) (Spark
  3.4.0 is already pre-warmed) before Blossom CI is deprecated. See
  [the standalone GPU CI guide](../.github/workflows/gpu-ci/AGENTS.md).
