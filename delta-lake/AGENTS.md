# Maintaining Delta Lake Modules

- **Databricks CI triggers & `DELTA_LAKE_ONLY`:** Edits under `delta-lake/`
  automatically select Databricks CI via
  [paths.json](../.github/workflows/databricks-ci/paths.json). If you add a new
  Databricks-only Delta module (`delta-spark*db*`), shared DB directory, or new
  Delta `TEST_MODE`, update both
  [paths.json](../.github/workflows/databricks-ci/paths.json)
  (`cluster.delta_only`, `cluster.single_runtime`) and
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json)
  (`path_owners`).
- **Scala 2.13 sync:** After editing any `pom.xml`, run
  `./build/make-scala-version-build-files.sh 2.13`. See
  [the Databricks CI guide](../.github/workflows/databricks-ci/AGENTS.md).
