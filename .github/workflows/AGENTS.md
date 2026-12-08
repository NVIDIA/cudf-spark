# Maintaining GitHub Actions

- **CPU CI:** [cpu-ci.yml](cpu-ci.yml) gates image and CI helper checks, not Maven.
  [Maven Verify](mvn-verify-check.yml) owns its PR triggers and check names.
  [mvn-verify-impact.py](mvn-verify-impact.py), its [rules](mvn-verify-paths.json),
  and the `maven-contexts` helper are reserved for a future integration.
- The [GPU CI gate](gpu-ci/AGENTS.md) covers standalone unit and integration tests.
  The [databricks workflow](databricks-ci/AGENTS.md) records its result in Actions.
  Keep workspace credentials in the trusted databricks workflow.
- For cache keys and inputs, see [Maven dependencies](../actions/maven-cache/AGENTS.md)
  or [standalone Spark archives](../actions/spark-archive-cache/AGENTS.md).
- For Docker recipes, publication and cleanup, see [ci-images/AGENTS.md](ci-images/AGENTS.md).
