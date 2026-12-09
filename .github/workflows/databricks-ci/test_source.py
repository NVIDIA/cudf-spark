# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise trusted revision selection and workload results using GitHub API snapshots."""

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import source

with patch.object(sys, "path", [str(source.HERE.parent / "gpu-ci"), *sys.path]):
    from groups import gpu_matrix
    import select_impact
    import standalone


BASE, HEAD, MERGE, OTHER = (c * 40 for c in "abcd")


def workflow_config(filename):
    """Read the actual workflow, including its YAML aliases, without extra test dependencies."""
    return json.loads(subprocess.check_output([
        "ruby", "-rjson", "-ryaml", "-e",
        "puts JSON.generate(YAML.safe_load(File.read(ARGV.fetch(0)), aliases: true))", str(source.HERE.parent / filename)]))


class ControllerWorkflowTest(unittest.TestCase):
    def test_databricks_runs_only_as_one_native_reusable_cell(self):
        parsed = workflow_config("databricks-ci.yml")
        events = parsed.get("on", parsed.get("true"))
        self.assertEqual(set(events), {"workflow_call"})
        aliases = ("aws2", "aws", "azure3")
        self.assertEqual(events["workflow_call"]["secrets"], {a: {"required": True} for a in aliases})
        self.assertEqual(set(events["workflow_call"]["inputs"]),
                         {"row", "base-branch", "base-sha", "head-sha", "merge-sha", "title-policy"})
        cell = parsed["jobs"]["cell"]
        self.assertEqual(cell["environment"], {"name": "databricks-ci", "deployment": False})
        self.assertIn("github.ref_protected", cell["if"])
        self.assertIn(f"github.workflow_ref == format('{source.REPO}/{source.NATIVE_WORKFLOW}@{{0}}', github.ref)", cell["if"])
        steps = cell["steps"]
        verify = next(i for i, step in enumerate(steps) if step.get("name") == "Verify the selected revision")
        self.assertTrue(steps[verify]["run"].strip().endswith("source.py --candidate candidate"))
        for i, step in enumerate(steps):
            if "DATABRICKS_PROFILES_JSON" in step.get("env", {}):
                self.assertGreater(i, verify)
        for step_id in ("attempts", "teardown"):
            bindings = next(step["env"] for step in steps if step.get("id") == step_id)
            self.assertEqual([bindings[a] for a in aliases], ["${{ secrets." + a + " }}" for a in aliases])
            self.assertEqual(bindings.get("GH_TOKEN"), "${{ github.token }}" if step_id == "attempts" else None)

    def test_protected_databricks_jobs_use_github_hosted_runners(self):
        for filename, job in (("databricks-ci.yml", "cell"), ("databricks-cleanup.yml", "reconcile")):
            with self.subTest(job=job):
                settings = workflow_config(filename)["jobs"][job]
                self.assertEqual(settings["runs-on"], "ubuntu-latest")
                environment = settings["environment"]
                name = environment.get("name") if isinstance(environment, dict) else environment
                self.assertEqual(name, "databricks-ci")
                self.assertNotIn("vars.DATABRICKS_CI_ENABLED", settings["if"])


class GithubReadTest(unittest.TestCase):
    def test_retry_get_only_for_transient_errors(self):
        for detail, retry in ((b"Get: unexpected EOF", True), (b"gh: unavailable (HTTP 503)", True),
                              (b"gh: bad token (HTTP 401)", False), (b"gh: not found (HTTP 404)", False),
                              (b"gh: EOF (HTTP 403)", False), (b"gh: rejected (HTTP 422)", False)):
            failure = subprocess.CalledProcessError(1, "gh", stderr=detail)
            with (self.subTest(detail=detail), patch.object(source.time, "sleep") as sleep,
                  patch.object(subprocess, "check_output", side_effect=[failure, b'{"id":9}']) as get):
                if retry:
                    self.assertEqual(source.api("actions/runs/9"), {"id": 9})
                    self.assertEqual(get.call_count, 2)
                    self.assertLessEqual(get.call_args_list[1].kwargs["timeout"], get.call_args_list[0].kwargs["timeout"])
                    sleep.assert_called_once_with(1)
                else:
                    with self.assertRaisesRegex(ValueError, "GitHub GET actions/runs/9 failed"):
                        source.api("actions/runs/9")
                    self.assertEqual(get.call_count, 1)
                    sleep.assert_not_called()
                self.assertEqual(get.call_args.args[0][0:4], ["gh", "api", "--method", "GET"])

    def test_deadline_exhaustion_and_invalid_response_are_not_retried(self):
        failure = subprocess.CalledProcessError(1, "gh", stderr=b"gh: (HTTP 502)")
        with (patch.object(source.time, "monotonic", side_effect=[0, 0, 14.8]),
              patch.object(subprocess, "check_output", side_effect=failure) as get,
              self.assertRaisesRegex(ValueError, "HTTP 502, attempt 1/3")):
            source.api("pulls/8", timeout=15)
        self.assertEqual(get.call_count, 1)

        with patch.object(subprocess, "check_output", return_value=b"not JSON") as get, self.assertRaises(ValueError):
            source.api("pulls/8")
        self.assertEqual(get.call_count, 1)

    def test_transient_read_stops_after_three_attempts(self):
        failure = subprocess.CalledProcessError(1, "gh", stderr=b"unexpected EOF")
        with (patch.object(source.time, "sleep") as sleep,
              patch.object(subprocess, "check_output", side_effect=failure) as get,
              self.assertRaisesRegex(ValueError, "EOF, attempt 3/3")):
            source.api("pulls/8")
        self.assertEqual(get.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])


class StandaloneImpactTest(unittest.TestCase):
    scala = "tests/src/test/scala/example/ImpactFixtureSuite.scala"
    python = "integration_tests/src/main/python/impact_fixture_test.py"
    suite = """package example
import org.scalatest.funsuite.AnyFunSuite

class ImpactFixtureSuite extends AnyFunSuite {
  test("filter") { assert(1 == 1) }
}
"""
    cases = """import pytest

def twice(x):
    return x + x

@pytest.mark.parametrize("value", [1, 2])
def test_impact_twice(value):
    assert twice(value) == 2 * value

def test_impact_zero():
    assert twice(0) == 0
"""
    full = {"unit": None, "integration": None}

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q")
        self.base = self.commit({
            self.scala: self.suite, self.python: self.cases,
            select_impact.RULES_PATH: (source.HERE.parents[2] / select_impact.RULES_PATH).read_text(),
            select_impact.DB_RULES_PATH: (source.HERE / "paths.json").read_text(),
            ".github/gpu-ci-suites.json": json.dumps({"suites": {"integration": {
                "shard_overrides": {"impact_fixture_test.py": 2}}}}),
        })

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
                                        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                                       cwd=self.root, text=True).strip()

    def commit(self, files):
        for name, contents in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if contents is None:
                path.unlink()
            elif isinstance(contents, bytes):
                path.write_bytes(contents)
            else:
                path.write_text(contents, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def plan(self, base, merge):
        return select_impact.select_impact(self.root, base, merge, runtime="standalone")

    def test_release_pr_cannot_change_its_own_gpu_cutoff(self):
        catalog = ".github/gpu-ci-suites.json"
        repo = source.HERE.parents[2]
        config = json.loads((repo / catalog).read_text())
        configs = {floor: json.dumps(dict(config, minimum_release=floor)) for floor in ("90.12", "91.01")}
        expected = {g["group"] for suite in config["suites"].values() for g in suite["groups"]}
        files = {p: (repo / p).read_text() for p in
                 ("pom.xml", "scala2.13/pom.xml", ".github/actions/spark-archive-cache/releases.json")}
        no_catalog = self.commit({**files, catalog: None})
        base = self.commit({catalog: configs["90.12"]})
        raised = self.commit({catalog: configs["91.01"], "product.scala": "changed"})

        def groups(base, merge):
            rev = dict(branch="release/90.12", base=base, merge=merge, policy="0000")
            if not source.eligible_target(self.root, base, rev["branch"], rev["policy"]):
                return set()
            return {r["group"] for r in source.standalone_rows(self.root, rev)}

        with patch.object(source, "GPU_POLICY", self.root / catalog), patch.dict(os.environ, GITHUB_WORKSPACE=str(self.root)):
            self.assertEqual(groups(base, raised), expected)
            self.assertEqual(groups(no_catalog, raised), set())  # First rollout: use the configured floor.
            lowered = self.commit({catalog: configs["90.12"], "product.scala": "changed again"})
            self.assertEqual(groups(raised, lowered), set())
            self.assertEqual(groups(no_catalog, lowered), expected)
            invalid = self.commit({catalog: "{}"})
            with self.assertRaisesRegex(ValueError, "minimum_release"):
                groups(invalid, lowered)
            with self.assertRaises(subprocess.CalledProcessError):
                groups("f" * 40, lowered)

    def test_unavailable_path_selector_requires_a_runnable_fallback(self):
        runner = source.HERE.parent / "gpu-ci/select-groups.sh"
        catalog = ".github/gpu-ci-suites.json"
        group = {"group": "unit-212-1", "scala": "2.12", "shims": [{"shim": "340", "unit-group": "ut1"}]}
        files = {
            "pom.xml": "<project><profiles><profile><id>release340</id></profile></profiles></project>",
            "scala2.13/pom.xml": "<project/>",
            ".github/actions/spark-archive-cache/releases.json": "{}",
        }
        for suites, expected in (({}, None), ({"unit": {"enabled": False}}, None),
                                 ({"unit": {"groups": [group]}}, group["group"])):
            with self.subTest(suites=suites):
                base = self.commit({**files, catalog: json.dumps({"suites": suites})})
                # A proposed catalog must not suppress its own validation.
                candidate = {"unit": {"enabled": False, "exclude_paths": ["**"], "groups": [group]}}
                merge = self.commit({catalog: json.dumps({"suites": candidate}), "change": str(base)})
                # This workspace intentionally has no checkout of the shared path selector.
                result = subprocess.run(["bash", runner, self.root, base, merge],
                                        env={**os.environ, "GITHUB_WORKSPACE": str(self.root)},
                                        capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Cannot select fallback GPU suites", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([r["group"] for r in json.loads(result.stdout)["include"]], [expected])

    def test_body_edits_select_only_the_changed_suite_and_case(self):
        scala = self.commit({self.scala: self.suite.replace("1 == 1", "2 == 2")})
        python = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        suites = ["example.ImpactFixtureSuite"]
        nodes = {2: ["impact_fixture_test.py::test_impact_twice"]}
        self.assertEqual(self.plan(self.base, scala), {"unit": suites, "integration": {}})
        self.assertEqual(self.plan(scala, python), {"unit": [], "integration": nodes})
        self.assertEqual(self.plan(self.base, python), {"unit": suites, "integration": nodes})

    def test_pytest_collection_or_unreadable_source_keeps_full_coverage(self):
        for label, changed in [
            ("decorator", self.cases.replace("[1, 2]", "[1, 2, 3]")),
            ("shared helper", self.cases.replace("x + x", "2 * x")),
            ("added case", self.cases + "\ndef test_impact_other():\n    assert twice(3) == 6\n"),
            ("renamed case", self.cases.replace("test_impact_twice", "test_impact_double")),
            ("invalid syntax", self.cases.replace("def test_impact_zero():", "def test_impact_zero(:")),
            ("unreadable blob", self.cases.encode() + b"\xff"),
        ]:
            with self.subTest(label):
                self.assertEqual(self.plan(self.base, self.commit({self.python: changed})), self.full)

    def test_images_and_docs_do_not_hide_or_broaden_real_edits(self):
        docs = self.commit({"jenkins/databricks/README.md": "Guide", "guide/graph.PNG": b"\x89PNG",
                            "skills/databricks/example.py": "# handled by Skills CI"})
        self.assertEqual(self.plan(self.base, docs), {"unit": [], "integration": {}})
        merge = self.git("commit-tree", f"{docs}^{{tree}}", "-p", self.base, "-p", docs, "-m", "test merge")
        db = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        for title, expected in (("Update guide", False), ("[Databricks] guide", True),
                                ("[skip ci] [databricks] guide", False)):
            self.assertEqual(db(self.root, self.base, docs, merge, title)["run"], expected)
        changed = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(self.base, changed),
                         {"unit": [], "integration": {2: ["impact_fixture_test.py::test_impact_twice"]}})
        renamed = self.commit({self.python: None, "guide/renamed.png": self.cases})
        self.assertEqual(self.plan(self.base, renamed), self.full)
        different_dir = self.commit({"DOCS/IMG/build.sh": "# new code"})
        self.assertEqual(self.plan(renamed, different_dir), self.full)

    def test_shared_scala_suite_keeps_full_coverage(self):
        base = self.commit({"tests/src/test/scala/example/Consumer.scala":
                            "package example\nclass Consumer extends ImpactFixtureSuite\n"})
        merge = self.commit({self.scala: self.suite.replace("1 == 1", "2 == 2")})
        self.assertEqual(self.plan(base, merge), self.full)

    def test_pytest_case_collected_from_another_module_keeps_full_coverage(self):
        base = self.commit({"integration_tests/src/main/python/second_fixture_test.py":
                            "from impact_fixture_test import test_impact_twice\n"})
        merge = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(base, merge), self.full)

    def test_adding_or_renaming_a_test_file_keeps_full_coverage(self):
        new_path = self.python.replace("impact_fixture_test", "other_fixture_test")
        added = self.commit({new_path: self.cases})
        renamed = self.commit({self.python: None})
        self.assertEqual(self.plan(self.base, added), self.full)
        self.assertEqual(self.plan(self.base, renamed), self.full)


class SourceTest(unittest.TestCase):
    minimum_release = "90.12"
    first_release_branch = f"release/{minimum_release}"
    previous_release_branch = "release/90.11"
    next_release_branch = "release/91.01"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.gpu_policy = root / "gpu-ci-suites.json"
        self.gpu_policy.write_text(json.dumps({"minimum_release": self.minimum_release}))
        self.patch(patch.object(source, "GPU_POLICY", self.gpu_policy))
        self.run = dict(id=88, run_attempt=1, workflow_id=7, path=source.NATIVE_WORKFLOW, event="push",
                        head_branch="pull-request/12", head_sha=HEAD, actor={"login": "copy-pr-bot[bot]"},
                        head_repository={"full_name": source.REPO}, status="in_progress", conclusion=None)
        self.pr = dict(number=12, state="open", title="Documentation", mergeable=True, merge_commit_sha=MERGE,
                       head={"sha": HEAD, "ref": "topic", "repo": {"full_name": "contributor/fork"}},
                       base={"sha": BASE, "ref": "main", "repo": {"full_name": source.REPO}})
        self.parents = [{"sha": BASE}, {"sha": HEAD}]
        self.target_ref = {"ref": "refs/heads/main", "object": {"type": "commit", "sha": BASE}}
        self.db = [dict(kind="databricks", runtime=v, mode=f"CI_PART{i}", group=f"db-{v}-part{i}")
                   for v in ("17.3", "18.3") for i in (1, 2)]
        self.copy, self.latest = HEAD, 88
        ref = "refs/heads/pull-request/12"
        self.patch(patch.dict(os.environ, {"GITHUB_REPOSITORY": source.REPO, "GITHUB_REF": ref,
                   "GITHUB_EVENT_NAME": "push", "GITHUB_ACTOR": "copy-pr-bot[bot]", "GITHUB_REF_PROTECTED": "true",
                   "GITHUB_WORKFLOW_REF": f"{source.REPO}/{source.NATIVE_WORKFLOW}@{ref}", "GITHUB_SHA": HEAD,
                   "GITHUB_RUN_ID": "88", "GITHUB_RUN_ATTEMPT": "1", "EXPECTED_HEAD": HEAD, "EXPECTED_BASE": BASE,
                   "EXPECTED_MERGE": MERGE, "EXPECTED_TARGET": "main", "EXPECTED_POLICY": "0000",
                   "DB_MODE": "CI_PART1", "DB_RUNTIME": "17.3", "PATH": os.defpath}, clear=True))
        self.patch(patch.object(source, "api", side_effect=self.api))
        self.patch(patch.object(standalone, "api", side_effect=self.api))
        self.patch(patch.object(source.time, "sleep"))
        self.posts = self.patch(patch.object(source.subprocess, "run"))

    def patch(self, p):
        self.addCleanup(p.stop)
        return p.start()

    def api(self, path, *, timeout=45):
        branch = "pull-request/12"
        marker = f"Selected {MERGE} policy {source.title_policy(self.pr['title'])} target {self.pr['base']['ref']}"
        selector = dict(name="select", head_sha=HEAD, run_id=88, run_attempt=1, status="completed", conclusion="success",
                        steps=[dict(name=marker, status="completed", conclusion="success")])
        views = {"actions/runs/88": self.run, "actions/runs/88/attempts/1/jobs?per_page=100":
                 {"total_count": 1, "jobs": [selector]}, f"git/ref/heads/{branch}": {"object": {"sha": self.copy}},
                 f"git/ref/heads/{self.pr['base']['ref']}": self.target_ref,
                 f"actions/workflows/7/runs?branch={branch}&event=push&head_sha={HEAD}&per_page=1":
                     {"workflow_runs": [{"id": self.latest}]},
                 "pulls/12": self.pr,
                 f'git/commits/{self.pr["merge_commit_sha"]}': {"sha": self.pr["merge_commit_sha"], "parents": self.parents}}
        return deepcopy(views[path])

    def cell(self):
        source.verify_cell(Path("."))

    def test_cluster_impact_is_independent_of_cpu_helper_tests(self):
        impact = runpy.run_path(str(source.HERE / "select-impact.py"))["cluster_impact"]
        cases = [
            ([], False),
            ([".github/workflows/gpu-ci/job_receipts.py", "README.md"], False),
            ([".github/actions/spark-archive-cache/archive.py"], False),
            ([".github/workflows/databricks-cleanup.yml"], True),
            (["scala2.13/delta-lake/pom.xml"], True),
            (["sql-plugin/src/main/spark400db173/Compat.scala"], True),
            (["sql-plugin/src/main/spark400/Compat.scala"], False),
            (["skills/databricks/setup.sh", "skills/docs.md"], False),
            (["skills/databricks/setup.sh", "README.md"], False),
            (["jenkins/databricks/README.md", "docs/img/databricks.png", "delta-lake/usage.rst"], False),
            (["guide/databricks.PNG", "screenshots/delta-lake/overview.webp"], False),
            (["SKILLS/databricks/entry.sh"], True),
            (["jenkins/databricks/README.md", "scala2.13/delta-lake/pom.xml"], True),
        ]
        for paths, expected in cases:
            with self.subTest(paths=paths):
                self.assertEqual(impact([os.fsencode(path) for path in paths]), expected)

    def test_combined_lane_selection_from_the_same_changes(self):
        root = source.HERE.parents[2]
        db_select = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        catalog = json.loads((root / ".github/gpu-ci-suites.json").read_text())["suites"]
        scala = "tests/src/test/scala/com/nvidia/spark/rapids/ExampleSuite.scala"
        python = "integration_tests/src/main/python/example_test.py"
        db = "jenkins/databricks/test.sh"
        suite, case = ["com.nvidia.spark.rapids.ExampleSuite"], ["example_test.py::test_example"]
        ut_full = {r["group"]: None for r in catalog["unit"]["groups"]}
        it_full = {r["group"]: None for r in catalog["integration"]["groups"]}
        ut_target = dict.fromkeys(ut_full, suite)
        it_target = {r["group"]: case for r in catalog["integration"]["groups"] if r["shard"] == 1}
        unavailable = subprocess.CalledProcessError(128, ["git", "diff"])
        versions = json.dumps({"17.3": "4.0.0", "18.3": "4.1.0"})
        combinations = [
            ([scala], ut_target, {}, False),
            ([python], {}, it_target, False),
            ([scala, db], ut_target, {}, True),
            ([python, db], {}, it_target, True),
            ([scala, python], ut_target, it_target, False),
            ([scala, python, db], ut_target, it_target, True),
            ([".github/workflows/gpu-ci/check-reports.py", python, db], ut_full, it_target, True),
            ([scala, ".github/workflows/gpu-ci/it.sh"], ut_target, it_full, False),
            ([db], {}, {}, True),
            (["pom.xml", scala, python], ut_full, it_full, False),
            (None, ut_full, it_full, True),  # Neither selector can read the diff.
        ]

        def base_json(repo, ref, path):
            self.assertEqual(ref, BASE)
            return json.loads((repo / path).read_text())

        for paths, ut, it, needs_db in combinations:
            with self.subTest(paths=paths):
                diff = unavailable if paths is None else b"\0".join(os.fsencode(p) for p in paths)
                with patch.object(subprocess, "check_output", side_effect=[f"{MERGE} {BASE} {HEAD}".encode(), diff]):
                    db_plan = db_select(root, BASE, HEAD, MERGE, self.pr["title"])
                self.assertEqual(db_plan["run"], needs_db)

                modes = {p: "100755" if p.endswith(".sh") else "100644" for p in paths or []}
                raw = b"".join(f":{mode} {mode} aabbcc ddeeff M\0{p}\0".encode() for p, mode in modes.items())
                with (
                    patch.object(subprocess, "check_output", side_effect=[unavailable if paths is None else raw]),
                    patch.object(select_impact, "base_json", side_effect=base_json),
                    patch.object(select_impact, "affected_suites", return_value=suite),
                    patch.object(select_impact, "affected_cases", return_value={1: case}),
                ):
                    standalone = gpu_matrix(root, ["unit", "integration"], BASE, MERGE)["include"]
                with (
                    patch.object(source, "standalone_rows", side_effect=AssertionError("DB must not dispatch UT/IT")),
                    patch.object(subprocess, "check_output", side_effect=[json.dumps(db_plan), versions]),
                ):
                    rows = source.db_rows(root, dict(base=BASE, head=HEAD, merge=MERGE, policy="0000"), self.pr["title"])
                self.assertEqual({r["group"]: r.get("targets") for r in standalone}, ut | it)
                self.assertEqual(rows, self.db if needs_db else [])

    def test_missing_invalid_or_disagreeing_base_rules_keep_full_standalone(self):
        root = source.HERE.parents[2]
        kinds = ["unit", "integration"]
        full = gpu_matrix(root, kinds)
        db_path = "jenkins/databricks/test.sh"
        current_rules = json.loads((root / select_impact.RULES_PATH).read_text())
        for base_rules in (FileNotFoundError("no impact policy"), {"file_owners": {}}, current_rules):
            def base_json(repo, ref, path):
                self.assertEqual(ref, BASE)  # Never use the candidate's policy to drop its own lanes.
                if path == select_impact.DB_RULES_PATH:
                    return {"cluster": {"exclusive_files": []}}
                self.assertEqual(path, select_impact.RULES_PATH)
                if isinstance(base_rules, Exception):
                    raise base_rules
                return base_rules

            with (
                self.subTest(base_rules=base_rules),
                patch.object(select_impact, "modified_files", return_value={db_path: "100755"}),
                patch.object(select_impact, "base_json", side_effect=base_json),
            ):
                self.assertEqual(gpu_matrix(root, kinds, BASE, MERGE), full)

    def test_db_selection_preserves_reduced_policy_and_confirms_cell(self):
        self.pr["title"] = "[Databricks] [REDUCED-IT]"
        with (patch.dict(os.environ, EXPECTED_POLICY="0110"),
              patch.object(source.subprocess, "check_output", side_effect=[
                  MERGE, b'{"run":true,"reduced_it":true}', b'{"17.3":"4.0.0","18.3":"4.1.0"}'] * 2)):
            self.cell()
            with patch.dict(os.environ, DB_RUNTIME="99.1"), self.assertRaisesRegex(ValueError, "not selected"):
                self.cell()
        self.posts.assert_not_called()

    def test_only_protected_copy_can_enter_databricks(self):
        legacy = f"{source.REPO}/.github/workflows/gpu-ci.yml@{os.environ['GITHUB_REF']}"
        for change in (dict(GITHUB_REF="refs/heads/main"), dict(GITHUB_REF_PROTECTED="false"),
                       dict(GITHUB_ACTOR="someone"), dict(GITHUB_REPOSITORY="fork/project"),
                       dict(GITHUB_WORKFLOW_REF=legacy), dict(GITHUB_WORKFLOW_REF="other"),
                       dict(GITHUB_EVENT_NAME="workflow_dispatch"),
                       dict(GITHUB_REF="refs/heads/pull-request/12-other")):
            with self.subTest(change=change), patch.dict(os.environ, change), self.assertRaises(ValueError):
                self.cell()
        standalone.api.assert_not_called()
        source.api.assert_not_called()

    def test_allocation_rechecks_mutable_approval_after_selection(self):
        with (patch.object(source.subprocess, "check_output", return_value=MERGE),
              patch.object(source, "db_rows", return_value=self.db) as plan):
            self.cell()
            for copied, latest, attempt, status, conclusion, error in (
                (OTHER, 88, 1, "in_progress", None, "branch has advanced"),
                (HEAD, 89, 1, "in_progress", None, "latest copy run ID"),
                (HEAD, 88, 2, "in_progress", None, "run_attempt"),
                (HEAD, 88, 1, "completed", "cancelled", "cancelled"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    self.copy, self.latest = copied, latest
                    self.run.update(run_attempt=attempt, status=status, conclusion=conclusion)
                    standalone.active_run("12", HEAD, "88", "1")
            plan.assert_called_once()

    def test_new_head_during_latest_run_lookup_cannot_allocate(self):
        def advance(path, **kwargs):
            if path.startswith("actions/workflows/"):
                self.copy = OTHER
            return self.api(path, **kwargs)

        with patch.object(standalone, "api", side_effect=advance), self.assertRaisesRegex(ValueError, "branch has advanced"):
            standalone.active_run("12", HEAD, "88", "1")

    def test_stale_selector_or_wrong_checkout_cannot_authorize_cell(self):
        with patch.object(source, "db_rows") as plan:
            with patch.object(source.subprocess, "check_output", return_value=OTHER), self.assertRaisesRegex(ValueError, "checkout"):
                self.cell()
            self.latest = 89
            with self.assertRaisesRegex(ValueError, "latest copy run"):
                self.cell()
            plan.assert_not_called()

    def test_native_failed_only_cell_uses_carried_selector_and_pinned_merge(self):
        self.run["run_attempt"] = 2
        path = "actions/runs/88/attempts/"
        def read(route, **kw):
            if route == path + "2/jobs?per_page=100":
                page = self.api(path + "1/jobs?per_page=100")
                page["jobs"][0].update(run_attempt=2, started_at="2001-01-01T00:00:00Z", completed_at="2001-01-01T00:01:00Z")
                return page
            if route == path + "2":
                return dict(id=88, run_attempt=2, run_started_at="2001-01-01T01:00:00Z")
            return self.api(route, **kw)
        with (patch.dict(os.environ, GITHUB_RUN_ATTEMPT="2"), patch.object(standalone, "api", side_effect=read) as calls,
              patch.object(source.subprocess, "check_output", return_value=MERGE),
              patch.object(source, "db_rows", return_value=self.db) as plan):
            self.cell()
        self.assertIn(path + "1/jobs?per_page=100", [c.args[0] for c in calls.call_args_list])
        self.assertEqual(plan.call_args.args[1]["merge"], MERGE)

    def test_retarget_title_and_original_selector_mismatch_refuse_work(self):
        for change in (dict(EXPECTED_TARGET=self.first_release_branch), dict(EXPECTED_POLICY="0100"),
                       dict(EXPECTED_HEAD=OTHER)):
            with self.subTest(change=change), patch.dict(os.environ, change), self.assertRaises(ValueError):
                self.cell()
        def read(route, **kw):
            value = self.api(route, **kw)
            if route.endswith("/jobs?per_page=100"):
                value["jobs"][0]["steps"][0]["name"] = f"Selected {OTHER} policy 0000 target main"
            return value
        with patch.object(standalone, "api", side_effect=read), self.assertRaisesRegex(ValueError, "parent GPU selection"):
            self.cell()

    def test_pending_and_stale_parents_share_readiness_budget(self):
        pending = dict(self.pr, mergeable=None, merge_commit_sha=None)
        stale = dict(self.pr, merge_commit_sha=OTHER)
        for snapshots, waits in (([self.pr], []), ([stale, self.pr], [2]), ([pending, stale, self.pr], [2, 5])):
            pr_reads = iter(snapshots)

            def read(path, *, timeout):
                if path == "pulls/12":
                    return next(pr_reads)
                if path == f"git/commits/{OTHER}":
                    return {"sha": OTHER, "parents": [{"sha": OTHER}, {"sha": HEAD}]}
                return self.api(path)

            with (self.subTest(waits=waits), patch.dict(os.environ, EXPECTED_MERGE=""),
                  patch.object(source.time, "sleep") as sleep, patch.object(source, "api", side_effect=read) as get):
                _, revisions = source.verify(self.run, "12")
                self.assertEqual(revisions["merge"], MERGE)
                self.assertEqual([c.args[0] for c in sleep.call_args_list], waits)
                self.assertEqual([c.args[0] for c in get.call_args_list].count("pulls/12"), len(snapshots))
                self.assertEqual([c.args[0] for c in get.call_args_list].count("git/ref/heads/pull-request/12"), len(waits))
                self.assertEqual(sum(c.args[0].startswith("git/commits/") for c in get.call_args_list),
                                 sum(p["mergeable"] is True for p in snapshots))
                if not waits:
                    self.assertEqual(get.call_count, 2)  # Matching PR base needs no target-ref GET.
                budgets = [c.kwargs["timeout"] for c in get.call_args_list]
                self.assertTrue(45 >= max(budgets) >= min(budgets) > 0)
                self.assertEqual(budgets, sorted(budgets, reverse=True))
                self.posts.assert_not_called()

        with (patch.object(source.time, "monotonic", side_effect=[0, 0, 44]),
              patch.object(source, "api", return_value=pending) as get, patch.object(source.time, "sleep") as sleep,
              self.assertRaisesRegex(ValueError, "Timed out")):
            source.verify(self.run, "12")
        get.assert_called_once()
        sleep.assert_not_called()

        self.parents = [{"sha": OTHER}, {"sha": HEAD}]
        with (patch.dict(os.environ, EXPECTED_BASE="", EXPECTED_MERGE=""), patch.object(source.time, "sleep") as sleep,
              patch.object(source, "api", side_effect=self.api) as get,
              self.assertRaisesRegex(ValueError, "3 readiness checks.*unexpected parents")):
            source.verify(self.run, "12")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 5])
        self.assertLessEqual(get.call_count, 11)  # Three PR/commit/ref observations and two copy rechecks.

    def test_readiness_retry_does_not_follow_changed_identity(self):
        pending = dict(self.pr, mergeable=None, merge_commit_sha=None)
        for changes in ({"base": dict(self.pr["base"], sha=OTHER)},
                        {"base": dict(self.pr["base"], ref=self.first_release_branch)},
                        {"head": dict(self.pr["head"], ref="another")}, {"head": dict(self.pr["head"], sha=OTHER)},
                        {"head": dict(self.pr["head"], repo={"full_name": "another/fork"})}, {"title": "[skip ci]"}):
            snapshots = iter((pending, dict(self.pr, **changes)))

            def read(path, *, timeout):
                return next(snapshots) if path == "pulls/12" else self.api(path)

            with (self.subTest(changes=changes), patch.dict(os.environ, EXPECTED_BASE="", EXPECTED_POLICY=""),
                  patch.object(source, "api", side_effect=read) as get, self.assertRaises(ValueError)):
                source.verify(self.run, "12")
            self.assertEqual(get.call_count, 3)  # PR, copied ref, changed PR; never fetch its commit.
        for changed in (dict(self.pr, mergeable=False), dict(self.pr, merge_commit_sha=OTHER)):
            with patch.object(source, "api", return_value=changed) as get, self.assertRaises(ValueError):
                source.verify(self.run, "12")
            get.assert_called_once()
        self.posts.assert_not_called()

    def test_wrong_merge_lineage_cannot_publish(self):
        for parents in ([HEAD, BASE], [BASE, OTHER], [OTHER, HEAD], [BASE, HEAD, OTHER]):
            with self.subTest(parents=parents):
                self.parents = [{"sha": sha} for sha in parents]
                with patch.object(source.time, "sleep") as sleep, self.assertRaisesRegex(ValueError, "parents"):
                    source.verify(self.run, "12", selected=(BASE, MERGE))
                sleep.assert_not_called()
                self.posts.assert_not_called()

    def test_base_advanced_after_plan_with_same_head(self):
        self.pr["base"]["sha"] = OTHER
        self.pr["merge_commit_sha"] = "e" * 40
        self.target_ref["object"]["sha"] = OTHER
        def read(path, *, timeout=45):
            if path == f"git/commits/{MERGE}":
                return {"sha": MERGE, "parents": [{"sha": BASE}, {"sha": HEAD}]}
            self.assertNotEqual(path, f"git/commits/{self.pr['merge_commit_sha']}")
            return self.api(path)
        with (patch.object(source, "api", side_effect=read), patch.object(source, "db_rows", return_value=self.db) as rows,
              patch.object(source.subprocess, "check_output", return_value=MERGE)):
            self.cell()
            self.assertEqual(rows.call_args.args[1]["merge"], MERGE)
        self.posts.assert_not_called()

    def test_stale_pr_base_accepts_only_verified_target_parent(self):
        self.parents[0]["sha"] = OTHER
        for target, pinned_base, pinned_merge in (("main", "", ""), (self.first_release_branch, OTHER, MERGE)):
            with (self.subTest(target=target), patch.dict(self.pr["base"], ref=target),
                  patch.dict(os.environ, EXPECTED_BASE=pinned_base, EXPECTED_MERGE=pinned_merge, EXPECTED_TARGET=target)):
                self.target_ref = {"ref": f"refs/heads/{target}", "object": {"type": "commit", "sha": OTHER}}
                source.api.reset_mock()
                # Model eight seconds spent on each completed GET, including the commit lookup.
                with patch.object(source.time, "monotonic", side_effect=lambda: 8 * source.api.call_count):
                    _, revisions = source.verify(self.run, "12")
                self.assertEqual((revisions["base"], revisions["head"], revisions["merge"]), (OTHER, HEAD, MERGE))
                calls = source.api.call_args_list
                self.assertEqual([c.args[0] for c in calls],
                                 ["pulls/12", f"git/commits/{MERGE}", f"git/ref/heads/{target}"])
                self.assertEqual([c.kwargs["timeout"] for c in calls], [45, 37, 29])
                source.time.sleep.assert_not_called()
        self.posts.assert_not_called()

    def test_unproven_parent_or_changed_pin_cannot_replace_pr_base(self):
        cases = (
            ("wrong ref", OTHER, HEAD, "refs/heads/topic", "commit", OTHER, ""),
            ("tag object", OTHER, HEAD, "refs/heads/main", "tag", OTHER, ""),
            ("target moved", OTHER, HEAD, "refs/heads/main", "commit", BASE, ""),
            ("wrong head", OTHER, BASE, "refs/heads/main", "commit", OTHER, ""),
            ("malformed sha", "short", HEAD, "refs/heads/main", "commit", "short", ""),
            ("old pin", OTHER, HEAD, "refs/heads/main", "commit", OTHER, BASE),
        )
        for label, first, second, ref, kind, sha, pinned in cases:
            with self.subTest(label=label), patch.dict(os.environ, EXPECTED_BASE=pinned):
                self.parents = [{"sha": first}, {"sha": second}]
                self.target_ref = {"ref": ref, "object": {"type": kind, "sha": sha}}
                source.api.reset_mock()
                with self.assertRaises(ValueError):
                    source.verify(self.run, "12")
                self.assertLessEqual(source.api.call_count, 3)  # The pinned merge's parents cannot change.
                source.time.sleep.assert_not_called()
                self.posts.assert_not_called()

    def test_skip_or_unsupported_branch_cannot_allocate(self):
        with patch.dict(os.environ, EXPECTED_POLICY="1000"), self.assertRaisesRegex(ValueError, "Invalid or skipped"):
            self.cell()
        standalone.api.assert_not_called()
        with (patch.dict(self.pr["base"], ref=self.first_release_branch),
              patch.dict(os.environ, EXPECTED_TARGET=self.first_release_branch),
              patch.object(source.subprocess, "check_output", side_effect=[
                  MERGE, b"100644 blob ...", b'{"minimum_release":"91.01"}']) as git,
              patch.object(source, "db_rows") as rows,
              self.assertRaisesRegex(ValueError, "ineligible under the selected base policy")):
            self.cell()
        self.assertEqual(git.call_args.args[0], ["git", "show", f"{BASE}:.github/gpu-ci-suites.json"])
        rows.assert_not_called()

    def test_release_eligibility_uses_configured_floor(self):
        for branch, eligible in ((self.previous_release_branch, False), (self.first_release_branch, True),
                                 (self.next_release_branch, True), ("main", True), ("topic", False),
                                 ("release/99.00", False), ("release/99.13", False)):
            with self.subTest(branch=branch):
                self.assertEqual(source.eligible_branch(branch, "0000"), eligible)

    def test_invalid_rollout_policy_cannot_select_or_skip_work(self):
        for contents in ("{", "[]", "{}", '{"minimum_release": 1}', '{"minimum_release": "90.13"}'):
            with self.subTest(contents=contents):
                self.gpu_policy.write_text(contents)
                with self.assertRaises(ValueError):
                    source.eligible_branch("main", "0000")
        self.gpu_policy.unlink()
        with self.assertRaises(FileNotFoundError):
            source.eligible_branch("main", "0000")

    def test_third_runtime_cannot_allocate_above_four_cell_budget(self):
        with (patch.object(source.subprocess, "check_output", side_effect=[
                MERGE, b'{"run":true,"reduced_it":false}', b'{"1.0":{}, "2.0":{}, "3.0":{}}']),
              self.assertRaisesRegex(ValueError, "6 Databricks cells; this workflow allows at most 4")):
            self.cell()
