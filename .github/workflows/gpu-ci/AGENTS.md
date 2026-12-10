# Maintaining standalone GPU tests

- Edit [gpu-ci-suites.json](../../gpu-ci-suites.json) for the minimum GPU CI release, runner architecture,
  Scala/shim assignments and IT shard overrides. Balance using measured durations.
- [impact-rules.json](impact-rules.json) is the single declarative source of truth for
  standalone test impact selection (update JSON rules rather than hardcoding paths/phases in Python):
  - `ignore_paths`: non-workload globs ignored by both standalone and Databricks selectors.
  - `file_owners`: exact paths needing full UT **or** IT (including known `100755` launchers).
  - `path_owners`: path globs (`*` single-segment, `**` multi-directory) routing to `unit`,
    `integration`, `databricks_only`, or a named `module_routes` entry. Keep
    `integration_tests/src/main/{scala,java,spark*}` and `integration_tests/pom.xml` unowned
    so they retain full UT and IT coverage; `integration_tests/src/test/{scala,spark*}` route to
    `unit` and `integration_tests/src/test/resources` routes to `integration`.
  - `module_routes`: named custom routing policies (e.g. `iceberg` -> full UT plus Scala 2.13 IT
    shard 2). Every custom owner used in `path_owners` must be defined here.
  - `databricks_shim_globs`: `databricks_only` source globs whose shimpler annotations must be
    verified on both `base` and `merge` to have zero standalone Spark targets before skipping
    standalone. All `databricks_only` paths also require controller and target
    [Databricks rules](../databricks-ci/paths.json) coverage.
  - `ut_rules`: `full_only_suites`, `shim_dependencies` (extra `(scala, shim)` targets pulled in
    by a shim, e.g. `411` -> `2.13/401`), and `versioned_path_prefixes` for `ut_impact.py`.
  - `it_special_phases`: special `files`, directory `prefixes`, `markers`, `phase_only_markers`,
    and `excluded_shell_refs` consumed by `it_impact.py`.
  - `scala_suite_bases` and `pytest_decorators`: eligible leaf suite bases and pytest markers.
- A rule change takes effect after it lands on the target branch; `load_rules` strictly validates
  every present optional section while accepting older 4-key base configs (`ignore_paths`,
  `file_owners`, `scala_suite_bases`, `pytest_decorators`). UT and IT impact are resolved
  independently (no cross-family widening on pure UT or IT changes). `select_impact.py` allows
  `A`/`M`/`D` regular files (rejecting symlinks, submodules, and mode changes) and may emit
  optional `unit_shims` and `integration_scalas` filters plus `shard -> None` full-shard entries
  consumed by `groups.py`. Missing or invalid rules, unknown executables, and mixed product/test
  edits keep full standalone coverage. `[databricks]` overrides path exclusions for Databricks.
- Keep [the dispatch worker](../gpu-ci-worker.yml) registered on `main`. The queue runs
  its definition from the copied PR ref and verifies the source SHA before testing.
  Keep worker timeouts, queue limits and the reporting gate consistent. On
  a failed-jobs rerun, a cancelled group is not a passing result.
- IT consumes the [standalone Spark archive](../../actions/spark-archive-cache/AGENTS.md).
  Never restore an AMD64 Maven cache on ARM64.
- When changing test selection, compare parameterized case IDs per Spark shim and phase
  against premerge logs, including `[reduced-it]`; equal totals can hide different cases.
