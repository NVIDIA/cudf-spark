# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PR 17162 diagnostic: exercise real selectors without ever checking out a fixture tree."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
# An exact suite or module name in another tracked script is itself a dependency.
UNIT = "tests/src/test/scala/com/nvidia/spark/rapids/OrcScan" + "RetrySuite.scala"
IT = "integration_tests/src/main/python/range" + "_test.py"
SUITE = "com.nvidia.spark.rapids." + Path(UNIT).stem
CASE = Path(IT).name + "::test_simple_" + "range"
DOC, DB = "README.md", "jenkins/databricks/test.sh"


def git(*args, env=None, data=None):
    return subprocess.check_output(["git", "--no-replace-objects", *args], env=env,
                                   input=data, text=True).strip()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rounds(base, head, merge, tmp):
    """Compare fixture diffs ending in the verified merge tree; export only real catalog rows."""
    check(all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (base, head, merge)), "Expected full SHAs")
    check(git("rev-list", "--no-walk", "--parents", "HEAD") == f"{merge} {base} {head}",
          "Checkout does not match the verified merge and its ordered parents")
    tree = git("rev-parse", f"{merge}^{{tree}}")
    objects = git("rev-parse", "--path-format=absolute", "--git-path", "objects")
    repo = tmp / "fixture.git"
    git("init", "--bare", "--quiet", str(repo))
    (repo / "objects/info/alternates").write_text(objects + "\n")
    env = dict(os.environ, GIT_DIR=str(repo), GIT_INDEX_FILE=str(tmp / "index"),
               GIT_WORK_TREE=str(ROOT), GIT_NO_REPLACE_OBJECTS="1",
               GIT_AUTHOR_NAME="fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
               GIT_COMMITTER_NAME="fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid")

    def fixture(paths):
        git("read-tree", tree, env=env)
        for path in paths:
            mode = git("ls-tree", tree, "--", path).split()[0]
            blob = subprocess.check_output(["git", "--no-replace-objects", "show", f"{tree}:{path}"], env=env)
            replacements = {UNIT: (b"assertResult(expectedTimestampUs)", b"assertResult(expectedTimestampUs+1)"),
                            IT: (b"spark.range(100)", b"spark.range(99)")}
            if path in replacements:
                new, old = replacements[path]
                check(blob.count(new) == 1, f"Expected a unique fixture anchor in {path}")
                blob = blob.replace(new, old)
            else:
                blob += b"\n"
            oid = subprocess.check_output(["git", "hash-object", "-w", "--stdin"], env=env, input=blob)
            git("update-index", "--cacheinfo", mode, oid.decode().strip(), path, env=env)
        before = git("commit-tree", git("write-tree", env=env), "-m", "fixture base", env=env)
        # The DB selector checks both parents. Give it a genuine private merge commit
        # with an identical result tree, never fake the parentage of the real merge.
        after = git("commit-tree", tree, "-p", before, "-p", head, "-m", "fixture merge", env=env)
        git("update-ref", "--no-deref", "HEAD", after, env=env)
        return before, after

    all_ut = {"unit-212-1", "unit-212-2", "unit-213-1", "unit-213-2"}
    target_it = {"it-212-2", "it-213-2"}
    all_it = target_it | {"it-212-1", "it-213-1"}
    suites = {name: [SUITE] for name in all_ut}
    cases = {name: [CASE] for name in target_it}
    broad = dict.fromkeys(all_ut | all_it)
    expected = {"unit": {"kind": "unit", "group": "unit-212-2", "scala": "2.12", "arch": "amd64",
                         "shims": [{"shim": "330", "unit-group": "ut2", "locale": "en_US.UTF-8"}], "targets": [SUITE]},
                "integration": {"kind": "integration", "group": "it-212-2", "scala": "2.12", "arch": "amd64",
                                "shim": "330", "shard": 2, "targets": [CASE]}}
    plan = {"merge": merge}
    for name, paths, title, groups, reason in (
        ("docs", [DOC], "diagnostic", {}, "no-databricks-impact"),
        ("unit", [UNIT], "diagnostic", suites, "no-databricks-impact"),
        ("integration", [IT], "diagnostic", cases, "no-databricks-impact"),
        ("both", [UNIT, IT], "diagnostic", {**suites, **cases}, "no-databricks-impact"),
        ("DB only", [DB], "diagnostic", {}, "databricks-path"),
        ("optional DB", [DOC], "diagnostic [databricks]", {}, "databricks-title"),
        ("mixed broad", [UNIT, IT, "pom.xml"], "diagnostic", broad, "no-databricks-impact"),
    ):
        before, after = fixture(paths)
        selection = subprocess.check_output(["bash", HERE / "select-groups.sh", ROOT, before, after], env=env)
        rows = json.loads(selection)["include"]
        check(len(rows) == len(groups) and {r["group"]: r.get("targets") for r in rows} == groups,
              f"{name}: unexpected standalone rows: {rows}")
        decision = subprocess.check_output([sys.executable, "-I", HERE.parent / "databricks-ci/select-impact.py",
                                            "--repo", ROOT, "--base", before, "--head", head, "--merge", after],
                                           env=dict(env, PR_TITLE=title))
        check(json.loads(decision) == {"run": reason != "no-databricks-impact", "reduced_it": False, "reason": reason},
              f"{name}: unexpected Databricks decision: {decision!r}")
        if name in expected:
            row, = (r for r in rows if r["group"] == expected[name]["group"])
            check(row == expected[name], f"{name}: GPU row is not the allowlisted Spark 330 workload")
            plan[name] = row
        print(f"{name}: {len(rows)} standalone rows; {reason}", file=sys.stderr)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "head", "merge"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as scratch:
        print(json.dumps(rounds(args.base, args.head, args.merge, Path(scratch)), separators=(",", ":")))
