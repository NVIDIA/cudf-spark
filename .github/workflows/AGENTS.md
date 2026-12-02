# Maintaining GitHub Actions

- **CPU CI:** [cpu-ci.yml](cpu-ci.yml) gates image and CI helper checks, not Maven.
  [Maven Verify](mvn-verify-check.yml) owns its PR triggers and check names.
  [mvn-verify-impact.py](mvn-verify-impact.py), its [rules](mvn-verify-paths.json),
  and the `maven-contexts` helper are reserved for a future integration.
- [Standalone GPU tests](gpu-ci/AGENTS.md) and [Databricks](databricks-ci/AGENTS.md)
  share one GPU result. Keep cloud credentials out of standalone workers.
- For cache keys and inputs, see [Maven dependencies](../actions/maven-cache/AGENTS.md)
  or [standalone Spark archives](../actions/spark-archive-cache/AGENTS.md).
- For Docker recipes, publication and cleanup, see [ci-images/AGENTS.md](ci-images/AGENTS.md).
