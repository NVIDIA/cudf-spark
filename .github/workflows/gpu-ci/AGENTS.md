# Maintaining standalone GPU tests

- Edit [gpu-ci-suites.json](../../gpu-ci-suites.json) for the minimum GPU CI release, runner architecture,
  Scala/shim assignments and IT shard overrides. Balance using measured durations.
- [impact-rules.json](impact-rules.json) is the single declarative source of truth for
  standalone test impact selection (update JSON rules rather than hardcoding paths/phases in Python):
  - `ignore_paths`: non-workload globs ignored by both standalone and Databricks selectors
    (including `.github/workflows/*` and `jenkins/databricks/tests/*`, so unrelated workflows,
    offline helper tests, rule configs, and pure impact selectors run `CPU CI` rather than
    blanket GPU suites — letting rule+test PRs demonstrate narrowed selection in the same PR;
    live GPU workflow/controller/execution files in `file_owners` and Databricks
    `cluster.execution_files` override this exclusion).
  - `file_owners`: exact paths needing full UT (`"unit"`), full IT (`"integration"`), or both
    (`"full"`), including known `100755` launchers and every live standalone GPU workflow,
    controller, and worker-execution script under `.github/workflows/` (`gpu-premerge.yml`,
    `gpu-ci-lane.yml`, `gpu-ci-worker.yml`, `copied.py`, `groups.py`, `job_receipts.py`,
    `standalone.py`, `source.py`, `run-group.sh`, `verify-group.sh`, `check-reports.py`,
    `it.{py,sh}`, `select-image.py`, `ci-images/select.py`, `ci-images/tag-baseline.py`,
    `build-local-image.sh`, `cache-key.sh`; overrides
    `ignore_paths`). When adding a new workflow or script under `gpu-ci/` or `databricks-ci/`,
    classify it explicitly in `file_owners` / `cluster.execution_files` (or in the selector/offline
    inventory test in `test_source.py`).
  - `path_owners`: path globs (`*` single-segment, `**` multi-directory) routing to `unit`,
    `integration`, `databricks_only`, `product_shim` (or legacy `databricks_shim`), or a named
    `module_routes` entry. Keep `integration_tests/src/main/{scala,java,spark*}`,
    `integration_tests/src/test/resources`, and `integration_tests/pom.xml` unowned so they
    retain full UT and IT coverage; `tests/**`, `sql-plugin/src/test/**`,
    `udf-compiler/src/test/**`, and `integration_tests/src/test/{scala,spark*}` route to `unit`.
    `product_shim` entries resolve exact affected standalone UT and IT shims via shimpler on
    both `base` and `merge` (running full `ci_unit` on affected shims, skipping unaffected IT
    shims, and skipping standalone completely only when zero standalone targets match and the PR
    merge's [Databricks rules](../databricks-ci/paths.json) cover the path).
  - `module_routes`: named custom routing policies supporting `"unit": "full" | "skip" | {"scalas": [...]}`
    and `"integration": "full" | "skip" | {"shard": 1|2, "scalas": [...]}` (e.g. `iceberg` -> full UT
    plus Scala 2.13 IT shard 2; `delta_213` -> Scala 2.13 UT and IT). Every custom owner used in
    `path_owners` must be defined here.
  - `ut_rules`: `full_only_suites`, `shim_dependencies` (extra `(scala, shim)` targets pulled in
    by a shim, e.g. `411` -> `2.13/401`), `versioned_path_prefixes`, `shared_suite_roots`
    (Maven test roots compiled for all standalone shims), and `scala_suite_mixins`
    (e.g. `RapidsTestsTrait`, `RapidsSQLTestsTrait` for AutoSparkUT targeting) consumed by `ut_impact.py`.
    A shared wrapper must use its own typed `SuiteTestSettings` companion to be targeted.
  - `it_special_phases`: special `files`, directory `prefixes`, `markers`, `phase_only_markers`,
    and `excluded_shell_refs` consumed by `it_impact.py`.
  - `scala_suite_bases` and `pytest_decorators`: eligible leaf suite bases and bare pytest marker
    names (consumers accept both `<name>` and `pytest.mark.<name>`).
- Shared Git blob reads, cached POM graph loading, shimpler selector parsing, `ignore_paths`
  matching, and canonical `ut_rules`/`it_special_phases` validators live in
  [impact_common.py](impact_common.py) (reused by `select_impact.py`, `ut_impact.py`,
  `it_impact.py`, and `databricks-ci/select-impact.py`).
- After verifying the copied PR head and ordered synthetic merge parents (`[base, head]`),
  pre-merge GPU CI runs selection, Databricks cell scripts, standalone workers, and the final gate
  — and reads [gpu-ci-suites.json](../../gpu-ci-suites.json),
  [impact-rules.json](impact-rules.json), and [paths.json](../databricks-ci/paths.json) — from
  the verified PR `merge` commit (not `base`/`main`). When a PR changes tests, test roots,
  suite bases/mixins, or phases, include the matching impact and workflow config updates
  (and selector unit tests via `python3 -m unittest discover -s .github/workflows/databricks-ci`)
  in the **same PR** so they take effect immediately and can be validated in that PR's `/ok to test`
  GPU CI run. `load_rules` strictly validates every present optional
  section while accepting older 4-key configs (`ignore_paths`, `file_owners`,
  `scala_suite_bases`, `pytest_decorators`, failing closed to full coverage for omitted optional
  sections). UT and IT impact are resolved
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
- Impact rules take priority over `[reduced-it]`: if impact selection needs no IT, IT workers
  are skipped; if specific IT targets are selected, `it.py` requires every requested target to
  be collected with zero failures and at least one requested target executed per selected file
  (logging partial skips in passing files without triggering full-shard fallback). Under
  `[reduced-it]`, `it.sh` passes `REDUCED_IT=true` through and `it.py` also lets zero-execution
  collected-but-skipped files pass without forcing a full-shard fallback (while still failing
  on test failures or missing/uncollected targets). On Databricks, `[databricks]` forces
  `run=True` while still following path/mode/runtime/target rules.
- When migrating Scala 2.12 tests from Spark 3.3.0 to 3.4.0 (before Blossom CI is deprecated),
  update [gpu-ci-suites.json](../../gpu-ci-suites.json) (`it-212-{1,2}` shim `330 -> 340`) and
  [releases.json](../../actions/spark-archive-cache/releases.json) together (`3.4.0` is already
  pre-warmed), and compare parameterized case IDs per Spark shim and phase against premerge logs,
  including `[reduced-it]`; equal totals can hide different cases.
- **Java/Scala package & test-class renames:** Ordinary `*Suite.scala` targeting in
  [ut_impact.py](ut_impact.py) derives package names dynamically from file paths, so package-only
  renames work automatically for leaf suites. However, if a rename changes `RapidsTestSettings` or
  `org.apache.spark.sql.rapids.suites`, update [ut_impact.py](ut_impact.py) and
  [select_impact.py](select_impact.py); if it renames suite base classes, AutoSparkUT mixins
  (`RapidsTestsTrait`, `RapidsSQLTestsTrait`), or `full_only_suites`, update
  [impact-rules.json](impact-rules.json); and if it changes upstream Maven coordinates/properties
  or `pom.xml` test/shade properties (`ai.rapids.refcount.debug`, package `<include>` filters),
  update [the Maven cache guide](../../actions/maven-cache/AGENTS.md) and sync `scala2.13/pom.xml`.
