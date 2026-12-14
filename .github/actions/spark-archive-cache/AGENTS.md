# Maintaining standalone Spark archives

When a standalone test adds, changes or drops a Spark distribution, update
[releases.json](releases.json) with the exact Apache tarball's published SHA-512.
Keep the Scala lane's primary `version` aligned with its default standalone IT
distribution; use the optional `additional` array for extra Spark distributions
that [cache.yml](../../workflows/cache.yml) should also warm (passed via the
optional `version` input / `archive.py --version`). Keep each entry until its
last standalone consumer is removed. A Maven-only shim does not need a tarball;
Databricks smoke tests use their workspace cache instead.

Run `python3 -m unittest discover -s .github/actions/spark-archive-cache`.
