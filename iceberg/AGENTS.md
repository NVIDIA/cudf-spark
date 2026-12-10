# Maintaining Iceberg Modules

- **Standalone GPU CI routing:** Edits strictly under `iceberg/` or
  `iceberg-common/` route to full UT plus Scala 2.13 IT shard 2 via
  `path_owners` and `module_routes` in
  [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json). If you add
  a new Iceberg module directory, test phase, or Scala 2.12 Iceberg IT phase,
  update [impact-rules.json](../.github/workflows/gpu-ci/impact-rules.json) and
  [it.sh](../.github/workflows/gpu-ci/it.sh).
- **Scala 2.13 sync:** After editing any `pom.xml`, run
  `./build/make-scala-version-build-files.sh 2.13`. See
  [the standalone GPU CI guide](../.github/workflows/gpu-ci/AGENTS.md).
