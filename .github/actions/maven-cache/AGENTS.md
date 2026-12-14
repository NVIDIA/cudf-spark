# Maintaining the Maven cache

- Keep [action.yml](action.yml), the [warmer](../../workflows/cache.yml) and
  the Verify/GPU consumers on the same branch, architecture, Scala and dependency
  fingerprint. A smaller Verify cache does not satisfy an IT runtime seed.
- Do not reuse stale mutable SNAPSHOTs or PR-built project artifacts. A restore
  failure must leave a clean repository and allow the real build to run.
- The warmer writes on `main`, where copied GPU branches can read its caches.
  Both Scala jobs must use the same pinned source and pass its **branch name** to
  the Maven action; the execution ref alone would label a release cache as `main`.
  For a release predating the forwarder, dispatch `cache.yml` on `main` with
  `source-branch=release/YY.MM` if the release has the cache actions.
- [settings.xml](settings.xml) configures Maven; Spark `--packages` uses
  [ivysettings.xml](ivysettings.xml). Test both warm and cold dependency paths.
- **Package / Maven coordinate renames (e.g. `#17434`):** [dependency-key.py](dependency-key.py)
  hardcodes `groupId` (`com.nvidia`), tracked POM properties (`cudf-spark-jni`,
  `cudf-spark-private`, `history-metrics.version`), and `cudf-spark-history-metrics-*`
  artifact prefixes. If a package migration renames upstream Maven coordinates or POM
  property names, update [dependency-key.py](dependency-key.py) and
  [test_dependency_key.py](test_dependency_key.py) in the same PR and keep
  `scala2.13/pom.xml` synced.
- Run `python3 -m unittest discover -s .github/actions/maven-cache`.
