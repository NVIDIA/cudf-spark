---
name: check-shim-compatibility
description: Review shim compatibility with a local agent by tracing source selection, callers, build profiles, and related PRs. Use when implementing or reviewing versioned shims, shared shim callers, Spark/Databricks profiles, or Shimpler source-selection changes.
---

# Check shim compatibility

Use source review and observed build evidence to assess compatibility.
This skill guides the agent; it does not run an automatic compatibility scan.
Preserve the calling workflow's validation and publication requirements. Reading
this skill does not authorize comments, pushes, PR updates, or merges.

## Establish scope and revisions

Fetch the intended upstream target branch after verifying the remote repository.
Record the target SHA and PR head SHA, and inspect the complete diff, including
removed or renamed files. When citing CI, use the job logs to identify the
exact checkout SHA, the profiles built, and the checks actually run. For a merge
checkout, verify the target and PR-head parents of that commit. For a head-only
checkout, limit the evidence to that head. Check later target changes separately
when reusing evidence from an older target.

Review versioned implementations, shared callers, Spark/Databricks profiles,
dependencies, and source-selection tools. For unrelated changes, follow the normal
review workflow without a shim-specific acknowledgement. Reviewers without local
git, CI, or build tools should review the visible diff and available sources,
report concrete findings, and avoid routine tool-unavailability boilerplate. Do
not infer a clean compatibility result or successful compilation from that review.

## Trace source selection and callers

Read the affected module's sources, root `pom.xml` and `scala2.13/pom.xml`.
Use the current build implementation as the source of truth:

- `build/get_buildvers.py` builds release-profile lists such as `no_snapshots`,
  `databricks`, and `all.buildvers`, applying exclusions by default (as used by
  `jenkins/version-def.sh`). Maven's `build/dyn_shim_detection.py` requests
  `all.buildvers` with `ignore_excluded_shims=True` and appends the active
  `buildver` if absent.
- `build/shimpler_source_graph.py` reads all source targets and their inheritance
  from each Scala POM.
- `build/shimpler_source_selectors.py` and `build/shimpler_source_resolver.py`
  define selector membership and which variant wins.
- `build/shimpler_source_generator.py` and `build/shim_source_task.py` generate
  the sources consumed by Maven.

Use the graph and resolver to identify affected targets, including targets that
inherit a changed variant. For source-selection changes, compare the variants
selected before and after the change. Prefer the existing inspector documented in
[Shim Development](../../../docs/dev/shims.md):

```bash
./build/shimpler sources --target <ver> --scala <2.12|2.13> --module <mod> --explain
```

`--module` is optional. Pass `--scala` explicitly when a target exists in both
Scala trees: shared `350`-`359` targets otherwise default to Scala 2.12. The
inspector reports annotated sources only; inspect unannotated shared sources
and their callers separately.

Trace each changed shim API to its callers and sibling implementations across
applicable profiles and Scala versions. Inspect wildcard imports, fully qualified
and same-package uses, inherited methods, signatures, and cross-module callers
when relevant. File overlap or an absent explicit import cannot establish
compatibility by itself.

For a new profile, inspect every shim family that module requires, including
files outside the PR diff. For changed selectors or shared source-selection
tools, inspect the affected existing profiles too. Check for missing providers,
competing generated destinations, and API or dependency mismatches. Source
selection alone does not establish API compatibility.

## Inspect related PRs

Use the GitHub API or available read-only tools to inspect PRs targeting the
same repository and branch:

- Open, non-Draft PRs from all authors, without an age cutoff; paginate the
  results and exclude the current PR and any PR marked WIP in its title.
- Merged changes between the target revision actually covered by applicable
  successful validation and the current target. If that revision or profile
  coverage is unknown, inspect from the PR/target common ancestor instead.

Prioritize recent related merges without discarding older changes in that range.
Read actual diffs to identify dependencies: a new caller may need another PR's
provider, a new profile may need a shim variant, or two PRs may change the same
API or selector. A shared Scala path alone is not a reason to flag every peer.
Record relevant peer heads and explain each concrete interaction. An association
alone is not a defect or a reason to delay the PR.

For a suspected interaction, review both diffs against the current target to
distinguish a new compatibility issue from defects already present in either PR.
Leave merge-conflict checks to the existing CI pipeline. State which candidates
remain uninspected if time or access limits the review.

## Validate and report

Use applicable GitHub Actions `.github/workflows/mvn-verify-check.yml` evidence
alongside Blossom premerge and the repository's build instructions. The GitHub
workflow compiles the non-snapshot OSS release matrix and runs
`shim-source-graph-tests`; Blossom runs its configured OSS build/test subset.
Read the actual matrix and job commands rather than assuming either covers every
target. Source-graph checks do not prove that every shared caller has a provider.

Check evidence for the actual target revision, head, and all affected profiles
and Scala versions, including existing Databricks targets and opt-in `500`.
Databricks profiles (`350db143`, `400db173`, `410db183`) are inheritance roots;
OSS inheritance coverage does not cover them. Neither the normal GitHub matrix
nor default non-Databricks Blossom premerge compiles these profiles or `500`.
For affected Databricks profiles, use applicable `[databricks]` CI evidence or the
Databricks build environment (`jenkins/databricks/build.sh` requires runtime JARs
under `/databricks/jars`); plain local Maven is insufficient. If that environment
is unavailable, verify selected providers and caller/API compatibility statically
and record the remaining compilation gap. Check `500` separately when affected.
Build unverified affected profiles when needed and feasible. Do not repeat an
equivalent validated build merely to produce a separate compatibility result.

For selector or Shimpler tool changes, also run:

```bash
python3 -m unittest discover -s build/tests -p 'test_shimpler*.py'
```

Report the reviewed head/target and relevant peer SHAs, concrete findings with
file/symbol/profile evidence, required dependency order, observed validation,
and remaining gaps. Keep existing target defects separate from new regressions.
Report specific compatibility evidence gaps that affect the result; do not add
generic tool-availability notices or claim unverified compilation. Refresh
affected evidence when relevant revisions or the build matrix change before
publication or merge.
