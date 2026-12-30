# Maintaining standalone Spark archives

When a standalone test adds, changes or drops a Spark distribution, update
[releases.json](releases.json) with the exact Apache tarball's published SHA-512.
Keep the Scala lane's primary `version` aligned with its default standalone IT
distribution; use the optional `additional` array for extra Spark distributions
that [cache.yml](../../workflows/cache.yml) should also warm (passed via the
optional `version` input / `archive.py --version`). Spark `3.4.0` is pre-warmed
under `"2.12".additional` ahead of switching Scala 2.12 default IT from `330`
to `340`; when completing that migration before Blossom CI is deprecated,
promote `3.4.0` to `"2.12".version` together with updating
[gpu-ci-suites.json](../../gpu-ci-suites.json). Keep each entry until its
last standalone consumer is removed. A Maven-only shim does not need a tarball;
Databricks smoke tests use their workspace cache instead.

Run `python3 -m unittest discover -s .github/actions/spark-archive-cache`.
