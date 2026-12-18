# Maintaining Databricks CI

- [paths.json](paths.json) separates CPU helper-test triggers from cluster
  selection and narrowing rules (`cluster.include_regex`, `cluster.exclude_regex`,
  `cluster.exclusive_files`, `cluster.execution_files`, `cluster.delta_only`,
  `cluster.single_runtime`, `cluster.targeted`, `cluster.build_only_prefixes`). Edit
  [paths.json](paths.json) rather than [select-impact.py](select-impact.py) to adjust
  narrowing paths, exclusions, or markers. `cluster.exclude_regex` suppresses cluster runs
  for offline helper tests (`jenkins/databricks/tests/`) and unrelated `.github/workflows/` files
  (validated by `CPU CI` instead of GPU clusters), never overriding `exclusive_files` or
  `execution_files`. After `control/.../source.py --bootstrap` verifies PR identity and ordered
  merge parents (`[base, head]`), pre-merge Databricks selection, cell scripts, and rules
  ([paths.json](paths.json) and the shared [non-workload paths](../gpu-ci/impact-rules.json)) run
  from the verified PR `merge` commit (not `base`/`main`) and share Git/shimpler helpers in
  [impact_common.py](../gpu-ci/impact_common.py),
  so include matching impact/workflow config updates and helper tests in the **same PR** as test
  or module changes to validate them immediately on `/ok to test`. Reserve
  `cluster.exclusive_files` for DB-only scripts under `jenkins/databricks/`
  (editing one selects Databricks without requiring standalone tests) and
  `cluster.execution_files` for every live Databricks workflow, controller, and execution script
  under `.github/workflows/` (`gpu-premerge.yml`, `databricks-ci.yml`, `copied.py`,
  `job_receipts.py`, `standalone.py`, `source.py`, `profiles.py`, `runtimes.py`, `attempts.py`,
  `workload.py`, `prior-cleanup.py`, `submodules.sh`, `capture_console.py`, `console_filter.py`; overrides
  `ignore_paths` and `exclude_regex` for Databricks — shared GPU/DB controllers also live in
  `gpu-ci/impact-rules.json:file_owners`).
  [select-impact.py](select-impact.py) reads `delta_only`, `single_runtime`,
  `targeted`, and `build_only_prefixes` from `merge:paths.json`
  (omitting an optional section disables only that narrowing optimization; parse or schema errors
  fail closed globally to full `CI_PART1`/`CI_PART2` and all DBRs). `[databricks]` forces `run=True` while still applying
  mode/runtime/target narrowing: pure Python IT diffs narrow via
  `gpu-ci/it_impact.affected_cases` (respecting `cluster.targeted` exclusions and
  `max_targets`) to `TARGETED` (`db-<runtime>-targeted`) or `DELTA_LAKE_ONLY`
  (`db-<runtime>-delta`) with `targets` passed via `DB_TARGETS_JSON` /
  `--targets-json` (never `EXTRA_ENVS`); non-path-triggered `[databricks]` PRs
  whose non-empty effective paths all match `cluster.build_only_prefixes` run
  `BUILD_ONLY` (`db-<runtime>-build`, build phase only, while workflow/doc-only
  PRs with explicit `[databricks]` keep full `CI_PART1`/`CI_PART2`); pure Delta diffs narrow
  to `DELTA_LAKE_ONLY` only when every test in matched test files is AST-verified
  on both base and merge with a marker in `required_markers`; and `runtimes`
  narrows only when every effective path matches `single_runtime` and is verified
  single-DBR on both base and merge via `shimpler` (`carryForward=none`) or an
  exclusive `delta-spark<shim>` module. Keep workspace tokens on the runner,
  out of build and test commands sent to the cluster.
- [runtimes.py](runtimes.py) reads the Scala 2.13 release profiles and the
  corresponding `DatabricksShimVersion` declarations. Use that result for
  scheduling and reporting. For a new shim, also verify the driver
  [build script](../../../jenkins/databricks/build.sh) selects its Maven profile;
  discovery does not add product support.
- [attempts.py](attempts.py) permits provider fallback only before the cell's single
  create request per attempt. A retry requires a proven unstarted workload, explicit
  evidence that no cluster was requested, or a failed or interrupted workload
  with verified removal. Empty cleanup alone never authorizes a retry. After passing tests,
  the separate cleanup step reports teardown problems without failing the workload.
  If job names or ownership tags change, update [prior-cleanup.py](prior-cleanup.py)
  and [cleanup-orphans.py](cleanup-orphans.py) together. Never delete an
  unverified cluster or start a replacement after uncertain teardown.
- Keep reusable HTTPS transport under [jenkins/databricks](../../../jenkins/databricks/);
  GitHub selection, attempt reporting and orphan cleanup belong here.
  Both test parts use pre-commit mode. Compare JUnit by runtime and pytest invocation;
  a passing report must not hide an empty or all-skipped one. The same applies to the
  Scala unit-test reports of the `CI_PART1` build. Keep `UNIT_TEST_RUNTIMES` in
  [workload.py](workload.py) in sync with `runUnitTests` in the
  [Blossom Jenkinsfile](../../../jenkins/Jenkinsfile-blossom.premerge-databricks).
  The existing build and test scripts select and cache the Maven and Spark
  distributions in `/dbfs/cached_jars`. Do not duplicate their version list.
- Run `python3 -m unittest discover -s .github/workflows/databricks-ci` and
  `python3 -m unittest discover -s jenkins/databricks/tests -p '*test*.py'` from the repo root.
- [CPU CI](../cpu-ci.sh) runs these helper tests for changes matching `helper_tests`
  in [paths.json](paths.json). Cover selection, failed-only retries and cleanup
  without allocating clusters.
- **Java/Scala package & artifact renames:** When renaming plugin packages,
  Spark entry-point classes, or shaded JAR artifact names, audit and update
  [test.sh](../../../jenkins/databricks/test.sh) (`RapidsShuffleManager`),
  [common_vars.sh](../../../jenkins/databricks/common_vars.sh) (`PCBS_CONF`),
  [cudf_udf_test.sh](../../../jenkins/databricks/cudf_udf_test.sh) (`rapids-4-spark_*.jar`),
  and [workload_v2.py](../../../jenkins/databricks/workload_v2.py) (`PLUGIN_JAR_RE`), and add
  `[databricks]` to the PR title if the migration diff does not touch a Databricks-matched path.
