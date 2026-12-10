# Maintaining standalone GPU tests

- Edit [gpu-ci-suites.json](../../gpu-ci-suites.json) for the minimum GPU CI release, runner architecture,
  Scala/shim assignments and IT shard overrides. Balance using measured durations.
- [impact-rules.json](impact-rules.json) lists `ignore_paths` (shared with Databricks),
  `file_owners` (exact paths needing full UT **or** IT, including known launchers),
  `path_owners` (path globs routing to `unit`, `integration`, `databricks_only`, or `iceberg`),
  eligible Scala suite bases, and pytest decorators. Ordinary tests need no entry.
  Keep `integration_tests/src/main/{scala,java,spark*}` and `integration_tests/pom.xml` unowned
  so they keep full UT and IT coverage; `integration_tests/src/test/{scala,spark*}` route to `unit`,
  `integration_tests/src/test/resources` routes to `integration`, and OSS `iceberg/` modules run
  full UT plus Scala 2.13 IT shard 2. `databricks_only` paths skip standalone only when both
  controller and target [Databricks rules](../databricks-ci/paths.json) cover them.
- A rule change takes effect after it lands on the target branch; `load_rules` accepts older
  4-key base configs without `path_owners`. UT and IT impact are resolved independently (no
  cross-family widening on pure UT or IT changes). `select_impact.py` allows `A`/`M`/`D` regular
  files (rejecting symlinks, submodules, and mode changes) and may emit optional `unit_shims` and
  `integration_scalas` filters plus `shard -> None` full-shard entries consumed by `groups.py`.
  Missing or invalid rules, unknown executables, and mixed product/test edits keep full
  standalone coverage. `[databricks]` overrides path exclusions for Databricks.
- Keep [the dispatch worker](../gpu-ci-worker.yml) registered on `main`. The queue runs
  its definition from the copied PR ref and verifies the source SHA before testing.
  Keep worker timeouts, queue limits and the reporting gate consistent. On
  a failed-jobs rerun, a cancelled group is not a passing result.
- IT consumes the [standalone Spark archive](../../actions/spark-archive-cache/AGENTS.md).
  Never restore an AMD64 Maven cache on ARM64.
- When changing test selection, compare parameterized case IDs per Spark shim and phase
  against premerge logs, including `[reduced-it]`; equal totals can hide different cases.
