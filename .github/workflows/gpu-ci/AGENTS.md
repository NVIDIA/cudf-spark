# Maintaining standalone GPU tests

- Edit [gpu-ci-suites.json](../../gpu-ci-suites.json) for the minimum GPU CI release, runner architecture,
  Scala/shim assignments and IT shard overrides. Balance using measured durations.
- [impact-rules.json](impact-rules.json) lists paths both GPU selectors ignore,
  eligible Scala suite bases and pytest decorators. Ordinary tests need no entry. Add an exact path to
  `file_owners` only if changes need the full UT **or** IT suite, not both.
  For DB-only scripts, use `cluster.exclusive_files` in the
  [Databricks rules](../databricks-ci/paths.json).
- A rule change takes effect after it lands on the target branch. Missing or
  invalid rules, shared fixtures, and mixed product/test edits keep full
  standalone coverage. `[databricks]` overrides path exclusions for Databricks.
- Keep [the dispatch worker](../gpu-ci-worker.yml) registered on `main`. The queue runs
  its definition from the copied PR ref and verifies the source SHA before testing.
  Keep worker timeouts, queue limits and the reporting gate consistent. On
  a failed-jobs rerun, a cancelled group is not a passing result.
- IT consumes the [standalone Spark archive](../../actions/spark-archive-cache/AGENTS.md).
  Never restore an AMD64 Maven cache on ARM64.
- When changing test selection, compare parameterized case IDs per Spark shim and phase
  against premerge logs, including `[reduced-it]`; equal totals can hide different cases.
