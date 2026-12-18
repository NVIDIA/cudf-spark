# Update the UDF Skills to the Latest cudf-spark Release

Run this periodically. When a new cudf-spark release is on Maven Central, it moves the `skills/` templates to it, fixes whatever the move breaks, tests on a local GPU, and prepares a PR.

**Scope:** the skills target **one default version**, the latest release. Make the build infra solid and the examples correct and idiomatic for that version. Do **not** add per-version tables, fallbacks or compatibility notes. Agents using another version can adapt the code. Keep skill text changes minimal and concise.

## 0. Check for a new release

```bash
set -o pipefail
curl -fsSL https://repo1.maven.org/maven2/com/nvidia/cudf-spark_2.12/maven-metadata.xml \
  | grep -oE '<version>[0-9]+\.[0-9]+\.[0-9]+</version>' | sed 's/<[^>]*>//g' | sort -V | tail -1
```

If the command fails or prints nothing, stop and report that the release check failed. Don't treat that as "no update". Compare the result with `<rapids4spark.version>` in `skills/udf-gen-test/templates/scala/pom.xml` on `main`. Stop and report "no update" if either:
- it is not newer, or
- a branch or open PR for this version already exists (`gh pr list --search "[SKILLS] Update skills to cudf-spark <ver>"`).

Work in a fresh worktree off the latest `main`, on branch `skills/cudf-spark-<ver>`.

## 1. Gather the facts for the new version

Derive each of these; don't guess:

| Fact | Source |
|---|---|
| Artifact ID | `cudf-spark_<scala>`. Confirm the POM, the unclassified jar and the `-cuda12` jar all exist on Maven Central. |
| cuDF / rapids-cmake tag | `v<major>.<minor>.00`. Confirm the tag exists in `rapidsai/cudf` and `rapidsai/rapids-cmake`. |
| CCCL / RMM | `rapids-cmake/cpm/versions.json` at that tag |
| Minimum CMake | `cmake_minimum_required` in `RAPIDS.cmake` at that tag, and in cuDF's `cpp/CMakeLists.txt` |
| CUDA toolkit | `https://nvidia.github.io/cudf-spark/docs/download.html` ("built against CUDA …") |
| Native jar layout | List `amd64/Linux/` in the `-cuda12` jar: is `libcudf.so` a single file or chunked (`libcudf.so.chunks/` + `.properties`)? Is `libnvcomp.so` present? Note any other new files. |

## 2. Update defaults and build infra

Follow `skills/docs/dev/VERSIONS.md`; it lists every file and property. Also:
- Make the CMake minimum consistent across these, and set the Dockerfile `CMAKE_VERSION` to at least that minimum:
  - the template `CMakeLists.txt`
  - `udf-convert-to-cuda/SKILL.md`
  - `references/NATIVE_BUILD_ENV.md`
  - both Dockerfiles: `templates/cuda/Dockerfile` and `skills/ci/Dockerfile.pre-merge`
- Make `extract-cudf-libs.sh` handle the jar layout you found.
- Remove stale version-transition text, e.g. the "Use cudf-spark_… for 26.12.0 and later" TODO in the POM and the legacy-artifact notes in VERSIONS.md / NATIVE_BUILD_ENV.md once they're obsolete.
- If VERSIONS.md missed a file you had to change, add it to VERSIONS.md.

## 3. Update API guidance for upstream changes

1. **Find what moved.** Read the RMM, cuDF and CCCL release notes between the old and new versions. Focus on:
   - stream and memory-resource types
   - device buffers and column construction
   - anything deprecated or removed

   Note what is deprecated now, not just what is removed: deprecated APIs go away next release.
2. **Compile with deprecations as errors.** Compile every native source agents copy against the new headers:
   - `skills/tests/resources/integer_multiply_by_2.*` (CI fixture)
   - `udf-convert-to-cuda/examples/*`
   - `udf-convert-to-cuda/templates/cuda/native/src/main/cpp/src/*`
   - the C++ snippets in `references/JNI_CUDA_GUIDE.md`, assembled into one `.cu` file

   For this check only, build with a temporary `CMakeLists.txt` whose CUDA flags replace `-w` with `-Werror=deprecated-declarations`, and add the same flag to `CMAKE_CXX_FLAGS`.
3. **Fix the sources.** Use the idioms the new cuDF headers themselves use: the types in cuDF's public signatures, its factories and its RAII containers.
4. **Update the guide to match.** Update `JNI_CUDA_GUIDE.md` and any other skill text that names those APIs. `grep -rn` the old names across `skills/` so no stale reference is left.
5. **Check the guide's rules still hold.** Stream and MR plumbing, allocation through the current device resource, and null handling: device code must check null masks before reading row data.
6. **Check for best-practice drift.** Between the old and new tags, diff cuDF's `cpp/doxygen/developer_guide/`, RMM's README and the CCCL docs for any APIs the guide uses. Change the guide only where its advice is now outdated or contradicted. Don't add new material just because upstream documents it.
7. **Match the default, not upstream `main`.** Every API the skills use must exist at the new default's tag. Don't adopt APIs that are only on `main`.

## 4. Test locally

Requirements (see `TESTING.md`):
- A local NVIDIA GPU. If the agent runs in a sandbox, run GPU commands outside it.
- `CUDACXX` and `CUDAToolkit_ROOT` point at the CUDA toolkit from step 1.
- CMake at least the step-1 minimum.
- `JAVA_HOME` set to the JDK version in the template POM's Maven compiler properties.

From `skills/`:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
pytest -m "not slow"
pytest -m slow -s          # all targets: cudf, sql, cuda
```

Also:
- **Build and run the cosine example end to end.** CI never builds `examples/`. Make a template project with the example sources and a matching CPU UDF and test, and run `CudfComparisonTest`. Rerun it under `compute-sanitizer --tool memcheck` with RMM pooling off.
- **Package check:** `jar tf target/*.jar | grep librapidsudfjni.so`.
- **Clean-room build:** build once through the template Dockerfile, so its pinned tool versions are proven too.

Everything must pass. If you can't get a check green, don't weaken it. Stop and report what fails and why.

## 5. Prepare the PR

- Commit with `git commit -s`, using the repo attribution lines.
- Title: `[SKILLS] Update skills to cudf-spark <ver>`. Label: `skills`.
- Fill in `.github/PULL_REQUEST_TEMPLATE.md`. Start the description with the line: "This PR was auto-generated by Claude." Then include:
  - the version facts from step 1
  - infra changes
  - API and guidance changes, each with the upstream PR or release note that motivated it
  - the exact test commands run and their results
  - for Performance, the justification that `skills/` is not shipped in the plugin
  - an AI-assistance disclosure
- End the description with a TODO checklist: `- [ ] Human review of the diff and description`.
- Push the branch to the fork and open the PR as a **draft**: `gh pr create --draft --repo NVIDIA/cudf-spark --base main --label skills …`. `AGENTS.md` allows this automated bump to open a draft without prior review. A human reviews it before marking it ready.
- Report the PR link, a one-paragraph summary, and anything you were unsure about.
