# Maintaining Python Integration Tests

- Ordinary `*_test.py` files under `integration_tests/src/main/python/` need no
  CI registration.
- **New pytest decorators or marks:** Add safe standalone markers to
  `pytest_decorators` in
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json).
- **New special test phases, modes, or launchers:** If a test file, directory,
  or marker requires custom runner flags, environment variables, extra JARs, or
  a dedicated service (such as `avro`, `regexp`, `tz_sensitive_test`,
  `shuffle_test`, `unity_catalog`, or `iceberg`), register it in
  `it_special_phases` / `file_owners` in
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json) and wire
  the phase in [it.sh](../.github/workflows/gpu-ci/it.sh).
- **Databricks & Delta tests:** When adding a new Delta/Databricks test pattern,
  marker, or `TEST_MODE`, update
  [paths.json](../.github/workflows/databricks-ci/paths.json) (`cluster.include_regex`,
  `cluster.delta_only`, `cluster.targeted`) and [test.sh](../jenkins/databricks/test.sh).
  Files containing unmarked tests that do not run under `-m delta_lake` must stay out
  of `DELTA_LAKE_ONLY`.
- **Spark 3.3.0 -> 3.4.0 Scala 2.12 migration:** `spark-3.4.0-bin-hadoop3.tgz` is
  already pre-warmed in GHA cache via
  [releases.json](../.github/actions/spark-archive-cache/releases.json). When
  migrating Scala 2.12 integration tests to Spark 3.4.0 (before Blossom CI is
  deprecated), update both [gpu-ci-suites.json](../.github/gpu-ci-suites.json)
  (`it-212-{1,2}` shim `330 -> 340`) and
  [releases.json](../.github/actions/spark-archive-cache/releases.json) (promote
  `3.4.0` to primary) in the same PR and verify `protobuf_test.py` and case-ID
  parity across shards.
- **Update & validate CI config in the same PR:** GPU CI selectors read
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json),
  [paths.json](../.github/workflows/databricks-ci/paths.json), and
  [gpu-ci-suites.json](../.github/gpu-ci-suites.json) from the PR's verified
  `merge` commit (not `main`). Include any marker, special-phase, launcher,
  Databricks/Delta pattern, or shim-assignment updates (plus selector tests via
  `python3 -m unittest discover -s .github/workflows/databricks-ci`) in the
  **same PR** so they take effect immediately and can be validated in that PR's
  GPU CI run.
- **Shared fixtures & JVM helpers:** Files under `integration_tests/src/test/resources/`
  and `integration_tests/src/main/{scala,java,spark*}/` are shared with Scala
  unit tests (`MortgageSparkSuite` and `integration_tests/src/test/scala/`), so
  edits there intentionally run both UT and IT. See
  [the standalone GPU CI guide](../.github/workflows/gpu-ci/AGENTS.md) and
  [the Databricks CI guide](../.github/workflows/databricks-ci/AGENTS.md).
