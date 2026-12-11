---
name: check-shim-compatibility
description: Review shim compatibility with a local agent by tracing source selection, callers, build profiles, merged target drift, and high-risk related PRs. Use when implementing or reviewing versioned shims, shared shim callers, Spark/Databricks profiles, or Shimpler source-selection changes.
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
git, CI, build tools, or GitHub API access should review the visible diff and
available sources, report concrete findings, and avoid routine
tool-unavailability boilerplate. Do not infer a clean compatibility result or
successful compilation from that review.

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

## Inspect target drift and high-risk open PRs

Separate merged target drift (mandatory, low-cost, local git) from concurrent
open-PR scanning (best-effort early warning for high-risk changes only).

### Merged target changes (required)

Always check commits merged into the target branch between the target revision
actually covered by applicable successful validation and the current fetched
target SHA. If that revision or profile coverage is unknown, inspect from the
PR/target common ancestor instead.

List changed files first before reading patches (for example via
`git diff --name-only <validated-base>..<target>`), and read diffs only for
files intersecting the PR's shim surface: touched shim directories or families,
modified shim APIs or callers, root `pom.xml`, `scala2.13/pom.xml`,
`shim-deps/`, `scala2.13/shim-deps/`, `build/shimpler*`,
`build/shim_source_task.py`, `build/get_buildvers.py`,
`build/dyn_shim_detection.py`, or `src/main/` in affected modules when adding a
profile or changing a shared shim API signature or selector. Prioritize recent
related merges without discarding older changes in that range.

### Concurrent open PRs (high-risk changes only, best-effort)

Do not require routine reviewers to scan every open PR on the target branch.
Open-PR screening is inherently best-effort early warning and cannot eliminate
merge-time races between independently green PRs; authoritative protection
against concurrent merge conflicts remains pre-merge CI against the current
target (or Merge Queue).

Run open-PR screening only when the PR makes a high-risk shim change — adding
or modifying a Spark/Databricks build profile, editing POM shim inheritance or
Shimpler source-selection rules, or changing/removing a shared shim API
signature — primarily as an author/pre-merge check. When run, record the
checked peer PR numbers and target SHA in the PR description or a comment so
reviewers do not repeat the scan.

When screening open PRs via the GitHub API or available read-only tools, triage
in two stages so unrelated patches are never fetched:

- **Stage 1 (metadata and changed-file paths only):** Paginate open, non-Draft
  PRs from all authors targeting the same repository and branch (excluding the
  current PR and WIP-titled PRs), fetching only PR number, title, head SHA, and
  changed file paths — never patch bodies. Drop unrelated PRs (docs-only,
  test-only, unrelated modules, operators, or file formats) and retain only
  peers whose changed paths plausibly intersect the PR's shim surface defined
  above.
- **Stage 2 (overlapping diffs only):** Fetch diffs only for the small retained
  set, focusing on overlapping files to check concrete dependencies (a new
  profile needing a peer's shim variant, a new caller needing a peer's
  provider, or two PRs modifying the same shim API or selector). A shared Scala
  path alone is not a reason to flag every peer, and an association alone is
  not a defect or a reason to delay the PR.

For a suspected interaction, review both diffs against the current target to
distinguish a new compatibility issue from defects already present in either
PR. Leave merge-conflict checks to the existing CI pipeline.

Agents with subagent support may delegate Stage 1 path filtering and Stage 2
candidate screening to a lighter subagent while verifying concrete interactions
in the main agent. During review, reviewers do not need to scan unrelated open
PRs; for high-risk changes, they may rely on the author's recorded check or
inspect only newly changed peers touching the overlapping surface. Reviewers
without GitHub API access, including cloud reviewers, skip external PR queries
and review the visible PR diff and repository sources. State which high-risk
candidates remain uninspected if time or access limits the check.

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

Report the reviewed head/target SHAs and any relevant merged-target commits or
peer PR SHAs inspected, concrete findings with file/symbol/profile evidence,
required dependency order, observed validation, and remaining gaps. Keep
existing target defects separate from new regressions.
Report specific compatibility evidence gaps that affect the result; do not add
generic tool-availability notices or claim unverified compilation. Refresh
affected evidence when relevant revisions or the build matrix change before
publication or merge.
