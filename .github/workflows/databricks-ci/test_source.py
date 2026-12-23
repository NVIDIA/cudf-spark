# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise trusted revision selection and workload results using GitHub API snapshots."""

from contextlib import chdir, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import source

with patch.object(sys, "path", [str(source.HERE.parent / "gpu-ci"), *sys.path]):
    from groups import gpu_matrix
    import impact_common
    import it as gpu_it
    import it_impact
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
        verify_lines = [line.strip() for line in steps[verify]["run"].strip().splitlines() if line.strip()]
        self.assertEqual(
            verify_lines[0],
            "python3 -I control/.github/workflows/databricks-ci/source.py --candidate candidate --bootstrap",
        )
        self.assertIn("python3 -I candidate/.github/workflows/databricks-ci/prior-cleanup.py", steps[verify]["run"])
        self.assertIn("bash candidate/.github/workflows/databricks-ci/submodules.sh candidate", steps[verify]["run"])
        self.assertEqual(
            verify_lines[-1],
            "python3 -I candidate/.github/workflows/databricks-ci/source.py --candidate candidate",
        )
        for i, step in enumerate(steps):
            if "DATABRICKS_PROFILES_JSON" in step.get("env", {}):
                self.assertGreater(i, verify)
        for step_id in ("attempts", "teardown"):
            step = next(s for s in steps if s.get("id") == step_id)
            self.assertIn("/usr/bin/python3 -I candidate/.github/workflows/databricks-ci/attempts.py", step["run"])
            bindings = step["env"]
            self.assertEqual([bindings[a] for a in aliases], ["${{ secrets." + a + " }}" for a in aliases])
            self.assertEqual(bindings.get("GH_TOKEN"), "${{ github.token }}" if step_id == "attempts" else None)

    def test_premerge_workflows_verify_merge_parents_before_running_candidate_scripts(self):
        gpu = workflow_config("gpu-premerge.yml")
        select_steps = gpu["jobs"]["select"]["steps"]
        plan = next(s for s in select_steps if s.get("id") == "plan")
        self.assertIn('git --no-replace-objects -C candidate rev-parse HEAD', plan["run"])
        self.assertIn('git --no-replace-objects -C candidate show -s --format=%P HEAD', plan["run"])
        self.assertIn("candidate/.github/workflows/gpu-ci/copied.py select", plan["run"])
        self.assertIn("control/.github/workflows/gpu-ci/copied.py select", plan["run"])
        profiles = next(s for s in select_steps if s.get("id") == "profiles")
        self.assertEqual(profiles["run"].strip(), "python3 -I candidate/.github/workflows/databricks-ci/profiles.py")

        self.assertEqual(
            gpu["jobs"]["select"]["outputs"].get("checkout"),
            "${{ steps.revision.outputs.checkout }}",
        )
        gate_steps = gpu["jobs"]["gate"]["steps"]
        cand_checkout = next(s for s in gate_steps if s.get("with", {}).get("path") == "candidate")
        self.assertEqual(
            cand_checkout.get("if"),
            "needs.select.result == 'success' && needs.select.outputs.checkout == 'true'",
        )
        gate_run = gate_steps[-1]["run"]
        self.assertIn('[[ "$SELECT_RESULT" == success && "$CHECKOUT" == true ]]', gate_run)
        self.assertIn('[[ -n "$MERGE_SHA" && "$HEAD_SHA" == "$GITHUB_SHA" ]]', gate_run)
        self.assertIn('git --no-replace-objects -C candidate rev-parse HEAD', gate_run)
        self.assertIn('git --no-replace-objects -C candidate show -s --format=%P HEAD', gate_run)
        self.assertIn("candidate/.github/workflows/gpu-ci/copied.py result", gate_run)
        self.assertIn("control/.github/workflows/gpu-ci/copied.py result", gate_run)

        # Behaviorally replay the exact gate shell step for checkout=true, checkout=false (no-op/[skip ci]),
        # failed selection, missing merge SHA, and mismatched parents.
        with TemporaryDirectory() as ws:
            ws_path = Path(ws)
            for side in ("control", "candidate"):
                stub = ws_path / side / ".github/workflows/gpu-ci/copied.py"
                stub.parent.mkdir(parents=True)
                stub.write_text(f'import sys; print("{side}:" + sys.argv[1])\n')
            cand = ws_path / "candidate"
            git_cfg = ["-c", "user.name=Fixture", "-c", "user.email=ci@example.invalid",
                       "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
            def cgit(*args):
                return subprocess.check_output(["git", *git_cfg, *args], cwd=cand, text=True).strip()
            cgit("init", "-q")
            cgit("add", ".")
            cgit("commit", "-qm", "base")
            base_sha = cgit("rev-parse", "HEAD")
            cgit("checkout", "-qb", "pr")
            (cand / "change.txt").write_text("pr\n")
            cgit("add", "change.txt")
            cgit("commit", "-qm", "head")
            head_sha = cgit("rev-parse", "HEAD")
            cgit("checkout", "-q", base_sha)
            cgit("merge", "--no-ff", "-qm", "merge", head_sha)
            merge_sha = cgit("rev-parse", "HEAD")

            def run_gate(cwd, *, select_result, checkout, merge=merge_sha, base=base_sha, head=head_sha):
                env = {
                    "PATH": os.environ["PATH"],
                    "SELECT_RESULT": select_result,
                    "CHECKOUT": checkout,
                    "BASE_SHA": base,
                    "HEAD_SHA": head,
                    "GITHUB_SHA": head_sha,
                    "MERGE_SHA": merge,
                }
                return subprocess.run(["bash", "-euo", "pipefail", "-c", gate_run], cwd=cwd, env=env,
                                      capture_output=True, text=True)

            def run_plan(cwd, *, checkout, merge=merge_sha, base=base_sha, head=head_sha):
                env = {
                    "PATH": os.environ["PATH"],
                    "CHECKOUT": checkout,
                    "BASE_SHA": base,
                    "HEAD_SHA": head,
                    "GITHUB_SHA": head_sha,
                    "MERGE_SHA": merge,
                }
                return subprocess.run(["bash", "-euo", "pipefail", "-c", plan["run"]], cwd=cwd, env=env,
                                      capture_output=True, text=True)

            ok_plan = run_plan(ws_path, checkout="true")
            self.assertEqual((ok_plan.returncode, ok_plan.stdout.strip()), (0, "candidate:select"))
            self.assertNotEqual(run_plan(ws_path, checkout="true", merge="").returncode, 0)
            self.assertNotEqual(run_plan(ws_path, checkout="true", base=OTHER).returncode, 0)

            ok_cand = run_gate(ws_path, select_result="success", checkout="true")
            self.assertEqual((ok_cand.returncode, ok_cand.stdout.strip()), (0, "candidate:result"))
            # checkout=false (e.g. [skip ci] or unsupported target) runs control even with a non-empty merge and no candidate dir.
            no_cand = ws_path / "no-cand"
            (no_cand / "control/.github/workflows/gpu-ci").mkdir(parents=True)
            (no_cand / "control/.github/workflows/gpu-ci/copied.py").write_text('import sys; print("control:" + sys.argv[1])\n')
            ok_plan_noop = run_plan(no_cand, checkout="false")
            self.assertEqual((ok_plan_noop.returncode, ok_plan_noop.stdout.strip()), (0, "control:select"))
            ok_noop = run_gate(no_cand, select_result="success", checkout="false")
            self.assertEqual((ok_noop.returncode, ok_noop.stdout.strip()), (0, "control:result"))
            ok_fail = run_gate(no_cand, select_result="failure", checkout="true")
            self.assertEqual((ok_fail.returncode, ok_fail.stdout.strip()), (0, "control:result"))
            # Checked-out success with empty merge or wrong parents must fail closed.
            self.assertNotEqual(run_gate(ws_path, select_result="success", checkout="true", merge="").returncode, 0)
            self.assertNotEqual(run_gate(ws_path, select_result="success", checkout="true", base=OTHER).returncode, 0)

        cpu = workflow_config("cpu-ci.yml")
        cpu_steps = cpu["jobs"]["select"]["steps"]
        pr_step = next(s for s in cpu_steps if s.get("id") == "pr")
        pr_script = pr_step["with"]["script"]
        self.assertIn("core.setOutput('base-sha', parents[0])", pr_script)
        self.assertIn("compareCommitsWithBasehead", pr_script)
        verify_idx = next(i for i, s in enumerate(cpu_steps) if s.get("name") == "Verify merge checkout")
        db_idx = next(i for i, s in enumerate(cpu_steps) if s.get("name") == "Test changed GPU and Databricks CI helpers")
        self.assertLess(verify_idx, db_idx)
        self.assertIn('git --no-replace-objects rev-parse HEAD', cpu_steps[verify_idx]["run"])
        self.assertIn('git --no-replace-objects show -s --format=%P HEAD', cpu_steps[verify_idx]["run"])
        self.assertEqual(cpu["jobs"]["select"]["outputs"].get("base-sha"), "${{ steps.pr.outputs.base-sha }}")
        self.assertEqual(cpu["jobs"]["validate"]["with"].get("base-sha"), "${{ needs.select.outputs.base-sha }}")
        self.assertEqual(cpu["jobs"]["validate"]["with"].get("merge-sha"), "${{ needs.select.outputs.merge }}")
        img_wf = workflow_config("build-docker-image.yml")
        img_steps = img_wf["jobs"]["build"]["steps"]
        img_verify_idx = next(i for i, s in enumerate(img_steps) if s.get("name") == "Verify merge checkout")
        img_recipe_idx = next(i for i, s in enumerate(img_steps) if s.get("id") == "recipe")
        self.assertLess(img_verify_idx, img_recipe_idx)
        self.assertIn('git --no-replace-objects rev-parse HEAD', img_steps[img_verify_idx]["run"])
        self.assertIn('git --no-replace-objects show -s --format=%P HEAD', img_steps[img_verify_idx]["run"])
        if shutil.which("node"):
            node_harness = """
const script = process.env.PR_SCRIPT;
const run = new Function('github', 'context', 'core', `return (async () => {\\n${script}\\n})();`);
const HEAD = 'a'.repeat(40), BASE = 'b'.repeat(40), BASE2 = 'c'.repeat(40), MERGE = 'd'.repeat(40);
const ctx = {
  actor: 'copy-pr-bot[bot]',
  repo: {owner: 'NVIDIA', repo: 'cudf-spark'},
  ref: 'refs/heads/pull-request/12',
  sha: HEAD,
  payload: {deleted: false, after: HEAD},
};
async function execCase(rest) {
  const outputs = {};
  const core = {setOutput: (k, v) => { outputs[k] = v; }, info: () => {}, notice: () => {}};
  await run({rest}, ctx, core);
  return outputs;
}
(async () => {
  // 1) Mid-poll base advance + initial getCommit 404 + ancestor parents[0] behind refs/heads/main.
  let pulls = 0, commits = 0;
  const out = await execCase({
    git: {
      getRef: async () => ({data: {object: {sha: HEAD}}}),
      getCommit: async () => {
        if (++commits === 1) throw Object.assign(new Error('Not Found'), {status: 404});
        return {data: {sha: MERGE, parents: [{sha: BASE}, {sha: HEAD}]}};
      },
    },
    pulls: {
      get: async () => {
        const n = ++pulls;
        return {data: {
          number: 12, state: 'open', title: 'CI test',
          mergeable: n === 1 ? null : true, merge_commit_sha: n === 1 ? null : MERGE,
          head: {sha: HEAD, ref: 'topic', repo: {full_name: 'fork/spark-rapids'}},
          base: {ref: 'main', sha: n === 1 ? BASE : BASE2, repo: {full_name: 'NVIDIA/cudf-spark'}},
        }};
      },
    },
    repos: {
      compareCommitsWithBasehead: async ({basehead}) => {
        if (basehead !== `${BASE}...refs/heads/main`) throw new Error('unexpected basehead: ' + basehead);
        return {data: {status: 'ahead', merge_base_commit: {sha: BASE}}};
      },
    },
  });
  if (out['base-sha'] !== BASE || out['merge-sha'] !== MERGE || out['cpu-scope'] !== true)
    throw new Error('unexpected outputs: ' + JSON.stringify(out));
  // 2) Trivial non-flag title edit during CPU CI gate recheck succeeds without failing.
  process.env.VERIFY_SELECTION = 'true';
  process.env.SELECTED_BASE = 'main';
  process.env.SELECTED_SKIP = 'false';
  await execCase({
    pulls: {
      get: async () => ({data: {
        number: 12, state: 'open', title: '[WIP] Reworded CI test title',
        head: {sha: HEAD}, base: {ref: 'main'},
      }}),
    },
  });
  delete process.env.VERIFY_SELECTION;
  // 3) Diverged parents[0] fails closed.
  let failed = false;
  const origSetTimeout = require('node:timers/promises').setTimeout;
  require('node:timers/promises').setTimeout = async () => {};
  try {
    await execCase({
      git: {
        getRef: async () => ({data: {object: {sha: HEAD}}}),
        getCommit: async () => ({data: {sha: MERGE, parents: [{sha: BASE}, {sha: HEAD}]}}),
      },
      pulls: {
        get: async () => ({data: {
          number: 12, state: 'open', title: 'CI test', mergeable: true, merge_commit_sha: MERGE,
          head: {sha: HEAD, ref: 'topic', repo: {full_name: 'fork/spark-rapids'}},
          base: {ref: 'main', sha: BASE2, repo: {full_name: 'NVIDIA/cudf-spark'}},
        }}),
      },
      repos: {
        compareCommitsWithBasehead: async () => ({data: {status: 'diverged', merge_base_commit: {sha: 'e'.repeat(40)}}}),
      },
    });
  } catch (e) {
    failed = /matching the current base/.test(e.message);
  } finally {
    require('node:timers/promises').setTimeout = origSetTimeout;
  }
  if (!failed) throw new Error('expected diverged parent to fail closed');
})().catch(e => { console.error(e); process.exit(1); });
"""
            res = subprocess.run(
                ["node", "-e", node_harness],
                env={"PATH": os.environ["PATH"], "PR_SCRIPT": pr_script,
                     "GITHUB_REPOSITORY": "NVIDIA/cudf-spark", "GITHUB_RUN_ATTEMPT": "1"},
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

        # Post-merge / scheduled cleanup workflow stays on its trusted branch checkout.
        cleanup = workflow_config("databricks-cleanup.yml")
        cleanup_text = json.dumps(cleanup)
        self.assertNotIn("merge-sha", cleanup_text)
        self.assertNotIn("candidate/.github/workflows/", cleanup_text)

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

    def commit(self, files, *, modes=None):
        for name, contents in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if contents is None:
                path.unlink()
            elif isinstance(contents, bytes):
                path.write_bytes(contents)
            else:
                path.write_text(contents, encoding="utf-8")
            if modes and name in modes and contents is not None:
                path.chmod(modes[name])
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def plan(self, base, merge):
        gpu_it.shard_overrides.cache_clear()
        return select_impact.select_impact(self.root, base, merge, runtime="standalone")

    def commit_from(self, parent, files, *, modes=None):
        self.git("checkout", "-q", parent)
        return self.commit(files, modes=modes)

    def make_merge(self, base, head):
        return self.git("commit-tree", f"{head}^{{tree}}", "-p", base, "-p", head, "-m", "test merge")

    def init_catalog_repo(self):
        repo = source.HERE.parents[2]
        return self.commit_from(self.base, {
            ".github/gpu-ci-suites.json": (repo / ".github/gpu-ci-suites.json").read_text(),
            "pom.xml": (repo / "pom.xml").read_text(),
            "scala2.13/pom.xml": (repo / "scala2.13/pom.xml").read_text(),
            ".github/actions/spark-archive-cache/releases.json": (
                repo / ".github/actions/spark-archive-cache/releases.json"
            ).read_text(),
        })

    def test_release_pr_uses_merge_gpu_cutoff(self):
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

        def groups(base, merge, branch="release/90.12"):
            rev = dict(branch=branch, base=base, merge=merge, policy="0000")
            if not source.eligible_target(self.root, rev["merge"], rev["branch"], rev["policy"], base=rev["base"]):
                return set()
            return {r["group"] for r in source.standalone_rows(self.root, rev)}

        # eligible_target must read strictly from the verified merge catalog, never control GPU_POLICY.
        with (patch.object(source, "GPU_POLICY", self.root / "nonexistent-gpu-policy.json"),
              patch.dict(os.environ, GITHUB_WORKSPACE=str(self.root))):
            self.assertEqual(groups(base, raised), set())
            self.assertEqual(groups(no_catalog, raised), set())
            lowered = self.commit({catalog: configs["90.12"], "product.scala": "changed again"})
            self.assertEqual(groups(raised, lowered), expected)
            lowered_from_no_catalog = self.commit_from(no_catalog, {catalog: configs["90.12"], "product.scala": "changed again"})
            self.assertEqual(groups(no_catalog, lowered_from_no_catalog), expected)
            # Pre-catalog release branch (neither base nor merge has the catalog) is ineligible without reading GPU_POLICY.
            self.assertFalse(source.eligible_target(self.root, no_catalog, "release/90.12", "0000", base=no_catalog))
            # Deleting the catalog on a cataloged release branch or on main fails closed.
            with self.assertRaisesRegex(ValueError, "Missing .github/gpu-ci-suites.json"):
                source.eligible_target(self.root, no_catalog, "release/90.12", "0000", base=base)
            with self.assertRaisesRegex(ValueError, "Missing .github/gpu-ci-suites.json"):
                source.eligible_target(self.root, no_catalog, "main", "0000", base=base)
            invalid = self.commit({catalog: "{}"})
            with self.assertRaisesRegex(ValueError, "minimum_release"):
                groups(base, invalid)
            with self.assertRaisesRegex(ValueError, "minimum_release"):
                groups(base, invalid, branch="main")
            with self.assertRaises(subprocess.CalledProcessError):
                groups(base, "f" * 40)

    def test_unavailable_path_selector_requires_a_runnable_fallback(self):
        runner = source.HERE.parent / "gpu-ci/select-groups.sh"
        catalog = ".github/gpu-ci-suites.json"
        group = {"group": "unit-212-1", "scala": "2.12", "shims": [{"shim": "340", "unit-group": "ut1"}]}
        files = {
            "pom.xml": "<project><profiles><profile><id>release340</id></profile></profiles></project>",
            "scala2.13/pom.xml": "<project/>",
            ".github/actions/spark-archive-cache/releases.json": "{}",
        }
        base_disabled = {"unit": {"enabled": False, "groups": [group]}}
        base = self.commit({**files, catalog: json.dumps({"suites": base_disabled})})
        for idx, (merge_suites, expected) in enumerate((
            ({}, None),
            ({"unit": {"enabled": False, "groups": [group]}}, None),
            ({"unit": {"groups": [group]}, "integration": {"enabled": False, "groups": [group]}}, None),
            ({"unit": {"groups": [group]}, "integration": {"enabled": False, "comment": "paused", "groups": [group]}}, group["group"]),
            ({"unit": {"groups": [group]}}, group["group"]),
        )):
            with self.subTest(merge_suites=merge_suites):
                merge = self.commit_from(base, {catalog: json.dumps({"suites": merge_suites}), "change": f"{base}-{idx}"})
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
        # Missing catalog on merge fails closed.
        base_ok = self.commit_from(base, {catalog: json.dumps({"suites": {"unit": {"groups": [group]}}})})
        merge_missing = self.commit_from(base_ok, {catalog: None, "change": "drop-catalog"})
        missing_result = subprocess.run(["bash", runner, self.root, base_ok, merge_missing],
                                        env={**os.environ, "GITHUB_WORKSPACE": str(self.root)},
                                        capture_output=True, text=True)
        self.assertNotEqual(missing_result.returncode, 0)
        self.assertIn(f"Missing {catalog}", missing_result.stderr)
        # When the path selector is present and rejects a malformed PR merge catalog, fail closed instead of falling back.
        with TemporaryDirectory() as ws:
            sel_dir = Path(ws) / "common/workflow-suite-selector"
            sel_dir.mkdir(parents=True)
            (sel_dir / "index.js").write_text(
                'exports.selectSuites = () => { throw new Error("Invalid suite catalog schema"); };\n'
            )
            merge_bad = self.commit_from(base_ok, {catalog: json.dumps({"suites": {"unit": {"groups": [group]}}}), "change": "bad"})
            rejected = subprocess.run(["bash", runner, self.root, base_ok, merge_bad],
                                      env={**os.environ, "GITHUB_WORKSPACE": ws},
                                      capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Suite catalog rejected by path selector", rejected.stderr)
            self.assertNotIn("selecting all enabled GPU suites", rejected.stderr)
            # Broken selector export/load (exit 2) still falls back to all enabled suites.
            (sel_dir / "index.js").write_text("module.exports = {};\n")
            fb = subprocess.run(["bash", runner, self.root, base_ok, merge_bad],
                                env={**os.environ, "GITHUB_WORKSPACE": ws},
                                capture_output=True, text=True)
            self.assertEqual(fb.returncode, 0, fb.stderr)
            self.assertEqual([r["group"] for r in json.loads(fb.stdout)["include"]], [group["group"]])
            # Wrong base (not merge^1) must fail closed.
            wrong_base = subprocess.run(["bash", runner, self.root, base, merge_bad],
                                        env={**os.environ, "GITHUB_WORKSPACE": ws},
                                        capture_output=True, text=True)
            self.assertNotEqual(wrong_base.returncode, 0)
            self.assertIn("does not match the candidate checkout", wrong_base.stderr)

    def test_two_parent_merge_diff_ignores_base_advances_and_covers_all_pr_commits(self):
        # Simulate a real PR synthetic merge: main advances independently with product/DB changes,
        # while the PR makes two commits (a ScalaTest body edit followed by a docs-only commit).
        fork_point = self.init_catalog_repo()
        pr_commit1 = self.commit_from(fork_point, {self.scala: self.suite.replace("1 == 1", "2 == 2")})
        pr_head = self.commit_from(pr_commit1, {"README.md": "Docs follow-up\n"})
        main_base = self.commit_from(fork_point, {
            "sql-plugin/src/main/scala/com/nvidia/spark/rapids/MainOnlyAdvance.scala": "object MainOnlyAdvance\n",
            "sql-plugin/src/main/spark350db143/scala/com/nvidia/spark/rapids/MainOnlyDb.scala": "object MainOnlyDb\n",
        })
        self.git("checkout", "-q", main_base)
        self.git("merge", "--no-ff", "-qm", "Synthetic PR merge", pr_head)
        merge = self.git("rev-parse", "HEAD")
        self.assertEqual(self.git("show", "-s", "--format=%P", merge).split(), [main_base, pr_head])

        # Standalone GPU impact compares base..merge: sees only the PR's ScalaTest edit (from commit 1),
        # ignoring main's unrelated product/DB commits and not fooled by commit 2 being docs-only.
        suites = json.loads((self.root / ".github/gpu-ci-suites.json").read_text())["suites"]
        matrix = gpu_matrix(self.root, suites, main_base, merge)
        self.assertTrue(matrix["include"])
        self.assertTrue(all(row["kind"] == "unit" and row["targets"] == ["example.ImpactFixtureSuite"]
                            for row in matrix["include"]))
        # Databricks impact compares base..merge: main's DB shim advance must NOT trigger Databricks.
        db_selector = source.HERE / "select-impact.py"
        db_plan = json.loads(subprocess.check_output(
            [sys.executable, "-I", str(db_selector), "--repo", str(self.root),
             "--base", main_base, "--head", pr_head, "--merge", merge],
            env={**os.environ, "PR_TITLE": "Narrow UT fix"},
            text=True,
        ))
        self.assertFalse(db_plan["run"])
        # select-groups.sh validates HEAD==merge and merge^1==main_base, passes only the base..merge PR files
        # to workflow-suite-selector, and rejects fork_point as base.
        runner = source.HERE.parent / "gpu-ci/select-groups.sh"
        with TemporaryDirectory() as ws:
            sel_dir = Path(ws) / "common/workflow-suite-selector"
            sel_dir.mkdir(parents=True)
            seen = Path(ws) / "seen.json"
            (sel_dir / "index.js").write_text(
                f'const fs = require("node:fs");\n'
                f'exports.selectSuites = (files, _catalog) => {{\n'
                f'  fs.writeFileSync({json.dumps(str(seen))}, JSON.stringify(files.map(f => f.filename)));\n'
                f'  return ["unit", "integration"];\n'
                f'}};\n'
            )
            ok = subprocess.run(["bash", runner, self.root, main_base, merge],
                                env={**os.environ, "GITHUB_WORKSPACE": ws},
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(sorted(json.loads(seen.read_text())), sorted([self.scala, "README.md"]))
            self.assertEqual(json.loads(ok.stdout), matrix)
            bad = subprocess.run(["bash", runner, self.root, fork_point, merge],
                                 env={**os.environ, "GITHUB_WORKSPACE": ws},
                                 capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("does not match the candidate checkout", bad.stderr)

    def test_body_edits_select_only_the_changed_suite_and_case(self):
        scala = self.commit({self.scala: self.suite.replace("1 == 1", "2 == 2")})
        python = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        suites = ["example.ImpactFixtureSuite"]
        nodes = {2: ["impact_fixture_test.py::test_impact_twice"]}
        self.assertEqual(self.plan(self.base, scala), {"unit": suites, "integration": {}})
        self.assertEqual(self.plan(scala, python), {"unit": [], "integration": nodes})
        self.assertEqual(self.plan(self.base, python), {"unit": suites, "integration": nodes})

    def test_pytest_edits_narrow_or_isolate_without_widening_unit(self):
        for label, changed, expected in [
            ("decorator", self.cases.replace("[1, 2]", "[1, 2, 3]"),
             {"unit": [], "integration": {2: ["impact_fixture_test.py::test_impact_twice"]}}),
            ("shared helper", self.cases.replace("x + x", "2 * x"),
             {"unit": [], "integration": {2: ["impact_fixture_test.py"]}}),
            ("added case", self.cases + "\ndef test_impact_other():\n    assert twice(3) == 6\n",
             {"unit": [], "integration": {2: ["impact_fixture_test.py::test_impact_other"]}}),
            ("renamed case", self.cases.replace("test_impact_twice", "test_impact_double"),
             {"unit": [], "integration": {2: ["impact_fixture_test.py"]}}),
            ("invalid syntax", self.cases.replace("def test_impact_zero():", "def test_impact_zero(:"),
             {"unit": [], "integration": None}),
            ("unreadable blob", self.cases.encode() + b"\xff",
             {"unit": [], "integration": None}),
        ]:
            with self.subTest(label):
                self.assertEqual(self.plan(self.base, self.commit_from(self.base, {self.python: changed})), expected)

    def test_images_and_docs_do_not_hide_or_broaden_real_edits(self):
        docs = self.commit({"jenkins/databricks/README.md": "Guide", "guide/graph.PNG": b"\x89PNG",
                            "skills/databricks/example.py": "# handled by Skills CI"})
        self.assertEqual(self.plan(self.base, docs), {"unit": [], "integration": {}})
        merge = self.make_merge(self.base, docs)
        db = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        for title, expected in (("Update guide", False), ("[Databricks] guide", True),
                                ("[skip ci] [databricks] guide", False)):
            self.assertEqual(db(self.root, self.base, docs, merge, title)["run"], expected)
        changed = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(self.base, changed),
                         {"unit": [], "integration": {2: ["impact_fixture_test.py::test_impact_twice"]}})
        renamed = self.commit({self.python: None, "guide/renamed.png": self.cases})
        self.assertEqual(self.plan(self.base, renamed), {"unit": [], "integration": None})
        different_dir = self.commit({"DOCS/IMG/build.sh": "# new code"})
        self.assertEqual(self.plan(renamed, different_dir), self.full)

    def test_shared_scala_suite_keeps_full_unit_without_widening_integration(self):
        base = self.commit({"tests/src/test/scala/example/Consumer.scala":
                            "package example\nclass Consumer extends ImpactFixtureSuite\n"})
        merge = self.commit({self.scala: self.suite.replace("1 == 1", "2 == 2")})
        self.assertEqual(self.plan(base, merge), {"unit": None, "integration": {}})

    def test_pytest_case_collected_from_another_module_keeps_full_integration_without_widening_unit(self):
        base = self.commit({"integration_tests/src/main/python/second_fixture_test.py":
                            "from impact_fixture_test import test_impact_twice\n"})
        merge = self.commit({self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(base, merge), {"unit": [], "integration": None})

    def test_adding_test_file_narrows_and_deleting_keeps_full_integration_only(self):
        new_path = self.python.replace("impact_fixture_test", "other_fixture_test")
        added = self.commit_from(self.base, {new_path: self.cases})
        deleted = self.commit_from(self.base, {self.python: None})
        expected_shard = gpu_it.shard_for("other_fixture_test.py", self.root)
        self.assertEqual(self.plan(self.base, added),
                         {"unit": [], "integration": {expected_shard: ["other_fixture_test.py"]}})
        self.assertEqual(self.plan(self.base, deleted), {"unit": [], "integration": None})

    def test_old_four_key_base_rules_stay_backward_compatible(self):
        current = json.loads((self.root / select_impact.RULES_PATH).read_text())
        old_rules = {k: v for k, v in current.items() if k != "path_owners"}
        old_base = self.commit_from(self.base, {select_impact.RULES_PATH: json.dumps(old_rules)})
        body_edit = self.commit_from(old_base, {self.python: self.cases.replace("2 * value", "value * 2")})
        self.assertEqual(self.plan(old_base, body_edit),
                         {"unit": [], "integration": {2: ["impact_fixture_test.py::test_impact_twice"]}})
        # Without path_owners on base, un-narrowed edits keep legacy full UT+IT fallback.
        broken = self.commit_from(old_base, {self.python: self.cases.replace("def test_impact_zero():", "def test_impact_zero(:")})
        self.assertEqual(self.plan(old_base, broken), self.full)
        bad_rules = self.commit_from(self.base, {select_impact.RULES_PATH: json.dumps({**current, "unexpected": True})})
        self.assertEqual(self.plan(bad_rules, self.commit_from(bad_rules, {self.python: self.cases.replace("2 * value", "value * 2")})),
                         self.full)

    def test_amd_regular_files_and_symlink_or_mode_change_rejection(self):
        base = self.commit_from(
            self.base,
            {"integration_tests/run_pyspark_from_build.sh": "#!/bin/bash\nexit 0\n"},
            modes={"integration_tests/run_pyspark_from_build.sh": 0o755},
        )
        # Known launcher (100755) routes cleanly to IT only.
        launcher_edit = self.commit_from(
            base,
            {"integration_tests/run_pyspark_from_build.sh": "#!/bin/bash\nexit 0 # tweak\n"},
            modes={"integration_tests/run_pyspark_from_build.sh": 0o755},
        )
        self.assertEqual(self.plan(base, launcher_edit), {"unit": [], "integration": None})
        # Unknown 100755 executable inside tests/ fails closed to full.
        exec_in_tests = self.commit_from(base, {"tests/tool.sh": "#!/bin/bash\n"}, modes={"tests/tool.sh": 0o755})
        self.assertEqual(self.plan(base, exec_in_tests), self.full)
        # Mode change 100644 -> 100755 fails closed to full.
        chmod_edit = self.commit_from(base, {self.python: self.cases}, modes={self.python: 0o755})
        self.assertEqual(self.plan(base, chmod_edit), self.full)
        # Symlink fails closed to full.
        self.git("checkout", "-q", base)
        (self.root / "tests/link.scala").symlink_to("ImpactFixtureSuite.scala")
        self.git("add", "-A")
        self.git("commit", "-qm", "symlink")
        self.assertEqual(self.plan(base, self.git("rev-parse", "HEAD")), self.full)

    def test_path_owners_family_isolation_and_iceberg_routing(self):
        base = self.init_catalog_repo()
        cases = [
            ("non-workload ignores", {
                ".github/CODEOWNERS": "* @team\n",
                ".github/copy-pr-bot.yaml": "ok: true\n",
                "jenkins/dependency-check.sh": "echo ok\n",
                "jenkins/Dockerfile-blossom.integration.ubuntu": "FROM ubuntu\n",
                "jenkins/Dockerfile-blossom.integration.rocky": "FROM rockylinux\n",
            }, {"unit": [], "integration": {}}),
            ("spark-build Dockerfile keeps full", {"jenkins/Dockerfile-blossom.ubuntu": "FROM ubuntu:22.04\n"}, self.full),
            ("IT helper only", {"integration_tests/src/main/python/delta_lake_utils.py": "x = 1\n"},
             {"unit": [], "integration": None}),
            ("UT helper only", {"tests/src/test/scala/example/Helper.scala": "package example\nobject Helper\n"},
             {"unit": None, "integration": {}}),
            ("integration_tests/src/test/scala+spark* -> UT", {
                "integration_tests/src/test/scala/example/S.scala": "object S\n",
                "integration_tests/src/test/spark330/scala/T.scala": "object T\n",
            }, {"unit": None, "integration": {}}),
            ("integration_tests/src/test/resources -> full (shared with MortgageSparkSuite UT)", {
                "integration_tests/src/test/resources/sample.csv": "a,b\n",
            }, self.full),
            ("integration_tests/src/main/scala -> full", {"integration_tests/src/main/scala/A.scala": "object A\n"}, self.full),
            ("integration_tests/src/main/java -> full", {"integration_tests/src/main/java/A.java": "class A {}\n"}, self.full),
            ("integration_tests/pom.xml -> full", {"integration_tests/pom.xml": "<project/>\n"}, self.full),
            ("DB-only paths -> 0 standalone", {
                "sql-plugin/src/main/spark400db173/scala/Compat.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["400db173"],"carryForward":"none"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject Compat\n'
                ),
                "delta-lake/delta-spark400db173/src/main/scala/Tx.scala": "object Tx\n",
                "delta-lake/common/src/main/databricks/D.scala": "object D\n",
                "delta-lake/common/src/main/db-400db173-410db183/B.scala": "object B\n",
                "jenkins/databricks/shutdown.py": "print(1)\n",
            }, {"unit": [], "integration": {}}),
            ("shared sql-plugin spark*db* shim targeting standalone Spark narrows to affected UT shim", {
                "sql-plugin/src/main/spark400db173/scala/SharedShim.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["400db173","420"],"carryForward":"none"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject SharedShim\n'
                ),
            }, {"unit": None, "integration": {}, "unit_shims": [["2.13", "420"]]}),
            ("unannotated sql-plugin spark*db* file keeps full coverage", {
                "sql-plugin/src/main/spark400db173/scala/NoHeader.scala": "object NoHeader\n",
            }, self.full),
            ("non-DB spark400/scala/mydb without shim header keeps full coverage", {
                "sql-plugin/src/main/spark400/scala/mydb/Foo.scala": "object Foo\n",
            }, self.full),
            ("sql-plugin and udf-compiler test paths -> UT only", {
                "sql-plugin/src/test/scala/com/nvidia/spark/rapids/PluginHelper.scala": "object PluginHelper\n",
                "udf-compiler/src/test/scala/com/nvidia/spark/rapids/UdfTest.scala": "object UdfTest\n",
            }, {"unit": None, "integration": {}}),
            ("versioned sql-plugin/src/test/spark420 narrows to exact UT shim", {
                "sql-plugin/src/test/spark420/scala/com/nvidia/spark/rapids/ShimHelper.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["420"],"carryForward":"sameMinor"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject ShimHelper\n'
                ),
            }, {"unit": None, "integration": {}, "unit_shims": [["2.13", "420"]]}),
            ("product_shim spark420-only -> unit shim 2.13/420 only (0 IT, no -Dsuites)", {
                "sql-plugin/src/main/spark420/scala/com/nvidia/spark/rapids/S420Prod.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["420"],"carryForward":"sameMinor"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject S420Prod\n'
                ),
            }, {"unit": None, "integration": {}, "unit_shims": [["2.13", "420"]]}),
            ("product_shim spark401 -> 2.13/401 UT + 2.13 IT only", {
                "sql-plugin/src/main/spark401/scala/com/nvidia/spark/rapids/S401Prod.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["401"],"carryForward":"none"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject S401Prod\n'
                ),
            }, {"unit": None, "integration": None, "unit_shims": [["2.13", "401"]], "integration_scalas": ["2.13"]}),
            ("product_shim unrepresented spark500 -> full 8 lanes", {
                "sql-plugin/src/main/spark500/scala/com/nvidia/spark/rapids/S500Prod.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["500"],"carryForward":"none"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject S500Prod\n'
                ),
            }, self.full),
            ("delta_213 route -> Scala 2.13 UT + Scala 2.13 IT only", {
                "delta-lake/delta-43x/src/main/scala/Delta43.scala": "object Delta43\n",
                "scala2.13/delta-lake/delta-40x/src/main/scala/Delta40.scala": "object Delta40\n",
            }, {"unit": None, "integration": None,
                "unit_shims": [["2.13", "350"], ["2.13", "401"], ["2.13", "420"]],
                "integration_scalas": ["2.13"]}),
            ("OSS iceberg/-only -> unit + 2.13 shard 2", {
                "iceberg/common/src/main/java/IcebergFileIO.java": "class IcebergFileIO {}\n",
                "iceberg-common/src/main/java/IcebergInputFile.java": "class IcebergInputFile {}\n",
            }, {"unit": None, "integration": {2: None}, "integration_scalas": ["2.13"]}),
            ("iceberg + IT helper removes 2.13 restriction", {
                "iceberg/common/src/main/java/IcebergFileIO.java": "class IcebergFileIO {}\n",
                "integration_tests/src/main/python/asserts.py": "x = 1\n",
            }, {"unit": None, "integration": None}),
        ]
        for label, files, expected in cases:
            with self.subTest(label):
                merge = self.commit_from(base, files)
                self.assertEqual(self.plan(base, merge), expected)

        # Verify groups.py expands OSS iceberg/-only to 4 UT lanes + it-213-2 and delta_213 to 2.13-only lanes.
        ice_merge = self.commit_from(base, {"iceberg/common/src/main/java/IcebergFileIO.java": "class IcebergFileIO {}\n"})
        gpu_it.shard_overrides.cache_clear()
        matrix = gpu_matrix(self.root, ["unit", "integration"], base, ice_merge)["include"]
        self.assertEqual([r["group"] for r in matrix], ["unit-212-1", "unit-212-2", "unit-213-1", "unit-213-2", "it-213-2"])
        self.assertTrue(all("targets" not in r for r in matrix))

        delta213_merge = self.commit_from(base, {"delta-lake/delta-43x/src/main/scala/Delta43.scala": "object Delta43\n"})
        delta213_matrix = gpu_matrix(self.root, ["unit", "integration"], base, delta213_merge)["include"]
        self.assertEqual([r["group"] for r in delta213_matrix], ["unit-213-1", "unit-213-2", "it-213-1", "it-213-2"])

        # product_shim base+merge defense: narrowing a shared [400db173,420] shim on base to DB-only on merge still tests 2.13/420.
        shared_path = "sql-plugin/src/main/spark400db173/scala/NarrowedShim.scala"
        shared_base = self.commit_from(base, {
            shared_path: (
                '/*** spark-rapids-shim-json-lines\n{"spark":["400db173","420"],"carryForward":"none"}\n'
                'spark-rapids-shim-json-lines ***/\nobject NarrowedShim\n'
            ),
        })
        narrowed_merge = self.commit_from(shared_base, {
            shared_path: (
                '/*** spark-rapids-shim-json-lines\n{"spark":["400db173"],"carryForward":"none"}\n'
                'spark-rapids-shim-json-lines ***/\nobject NarrowedShim\n'
            ),
        })
        self.assertEqual(self.plan(shared_base, narrowed_merge),
                         {"unit": None, "integration": {}, "unit_shims": [["2.13", "420"]]})

        # Legacy base using databricks_shim (before product_shim) still drops pure DB shims and keeps shared shims full.
        legacy_rules = json.loads((self.root / select_impact.RULES_PATH).read_text())
        legacy_rules["path_owners"].pop("sql-plugin/src/main/spark*/**/*.scala", None)
        legacy_rules["path_owners"].pop("sql-plugin/src/main/spark*/**/*.java", None)
        legacy_rules["path_owners"]["sql-plugin/src/main/spark*db*/**/*.scala"] = "databricks_shim"
        legacy_base = self.commit_from(base, {select_impact.RULES_PATH: json.dumps(legacy_rules)})
        self.assertEqual(
            self.plan(legacy_base, self.commit_from(legacy_base, {
                "sql-plugin/src/main/spark400db173/scala/LegacyDb.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["400db173"],"carryForward":"none"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject LegacyDb\n'
                ),
            })),
            {"unit": [], "integration": {}},
        )
        self.assertEqual(
            self.plan(legacy_base, self.commit_from(legacy_base, {
                "sql-plugin/src/main/spark400db173/scala/LegacyShared.scala": (
                    '/*** spark-rapids-shim-json-lines\n{"spark":["400db173","420"],"carryForward":"none"}\n'
                    'spark-rapids-shim-json-lines ***/\nobject LegacyShared\n'
                ),
            })),
            self.full,
        )

        # ignore_paths for selector rule configs: config-only edits trigger 0 GPU lanes, and config + cast_test.py narrows.
        db_select = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        cast_path = "integration_tests/src/main/python/cast_test.py"
        cast_src = "def test_cast_int():\n    assert 1 == 1\n\ndef test_cast_other():\n    assert 2 == 2\n"
        cfg_base = self.commit_from(base, {cast_path: cast_src})
        for cfg_path in (select_impact.RULES_PATH, select_impact.DB_RULES_PATH):
            with self.subTest(config_only=cfg_path):
                cfg_edit = self.commit_from(cfg_base, {cfg_path: (self.root / cfg_path).read_text() + "\n"})
                self.assertEqual(self.plan(cfg_base, cfg_edit), {"unit": [], "integration": {}})
                self.assertFalse(db_select(self.root, cfg_base, cfg_edit, self.make_merge(cfg_base, cfg_edit), "Tune rules")["run"])
        rules_plus_cast = self.commit_from(cfg_base, {
            select_impact.RULES_PATH: (self.root / select_impact.RULES_PATH).read_text() + "\n",
            cast_path: cast_src.replace("1 == 1", "3 == 3"),
        })
        cast_shard = gpu_it.shard_for("cast_test.py", self.root)
        self.assertEqual(self.plan(cfg_base, rules_plus_cast),
                         {"unit": [], "integration": {cast_shard: ["cast_test.py::test_cast_int"]}})

    def test_ut_impact_affected_suites_inner_class_added_and_special_fallbacks(self):
        inner_path = "tests/src/test/scala/example/InnerHelperSuite.scala"
        inner_suite = (
            "package example\n"
            "import org.scalatest.funsuite.AnyFunSuite\n\n"
            "class InnerHelperSuite extends AnyFunSuite {\n"
            "  class TestResources extends AutoCloseable { def close(): Unit = () }\n"
            '  test("ok") { assert(1 == 1) }\n'
            "}\n"
        )
        base = self.commit_from(self.base, {inner_path: inner_suite})
        # Inner helper class inside suite body still narrows.
        edited = self.commit_from(base, {inner_path: inner_suite.replace("1 == 1", "2 == 2")})
        self.assertEqual(self.plan(base, edited), {"unit": ["example.InnerHelperSuite"], "integration": {}})
        # Newly added leaf suite narrows to just the added suite.
        new_path = "tests/src/test/scala/example/AddedLeafSuite.scala"
        added = self.commit_from(base, {new_path: self.suite.replace("ImpactFixtureSuite", "AddedLeafSuite")})
        self.assertEqual(self.plan(base, added), {"unit": ["example.AddedLeafSuite"], "integration": {}})
        # Non-tests/ suite and special suites (FileCacheIntegrationSuite / DeltaRuntimeShimSuite) widen UT only.
        for label, path, name in (
            ("non-tests suite", "integration_tests/src/test/scala/example/ItScalaSuite.scala", "ItScalaSuite"),
            ("FileCacheIntegrationSuite", "tests/src/test/scala/example/FileCacheIntegrationSuite.scala", "FileCacheIntegrationSuite"),
            ("DeltaRuntimeShimSuite", "tests/src/test/scala/example/DeltaRuntimeShimSuite.scala", "DeltaRuntimeShimSuite"),
        ):
            with self.subTest(label):
                m = self.commit_from(base, {path: self.suite.replace("ImpactFixtureSuite", name)})
                self.assertEqual(self.plan(base, m), {"unit": None, "integration": {}})

    def test_ut_impact_affected_ut_shims_and_group_filtering(self):
        base = self.init_catalog_repo()
        def shim_suite(ver, cf, name="ShimTestSuite", extra=""):
            return (
                f'/*** spark-rapids-shim-json-lines\n{{"spark":["{ver}"],"carryForward":"{cf}"}}\n'
                f'spark-rapids-shim-json-lines ***/\npackage example\n'
                f'class {name} extends AnyFunSuite {{\n  test("a") {{ assert(true) }}{extra}\n}}\n'
            )

        # spark420 sameMinor -> unit-213-2 with shim 420 and targeted suite example.S420Suite.
        m420 = self.commit_from(base, {"tests/src/test/spark420/scala/example/S420Suite.scala": shim_suite("420", "sameMinor", "S420Suite")})
        self.assertEqual(self.plan(base, m420),
                         {"unit": ["example.S420Suite"], "integration": {}, "unit_shims": [["2.13", "420"]]})
        gpu_it.shard_overrides.cache_clear()
        mat420 = gpu_matrix(self.root, ["unit", "integration"], base, m420)["include"]
        self.assertEqual(len(mat420), 1)
        self.assertEqual(mat420[0]["group"], "unit-213-2")
        self.assertEqual(mat420[0]["shims"], [{"shim": "420", "unit-group": "scala213"}])
        self.assertEqual(mat420[0]["targets"], ["example.S420Suite"])

        # spark330 carryForward:all follows pom.xml shim.source.inherits (330 -> 340, not 350/401/420).
        m330 = self.commit_from(base, {"tests/src/test/spark330/scala/example/S330Suite.scala": shim_suite("330", "all", "S330Suite")})
        self.assertEqual(self.plan(base, m330),
                         {"unit": ["example.S330Suite"], "integration": {}, "unit_shims": [["2.12", "330"], ["2.12", "340"]]})
        mat330 = gpu_matrix(self.root, ["unit", "integration"], base, m330)["include"]
        self.assertEqual([(r["group"], [s["shim"] for s in r["shims"]], r.get("targets")) for r in mat330],
                         [("unit-212-1", ["340"], ["example.S330Suite"]), ("unit-212-2", ["330"], ["example.S330Suite"])])

        # spark350 carryForward:sameMinor -> (2.12, 356) and (2.13, 350).
        m350 = self.commit_from(base, {"tests/src/test/spark350/scala/example/S350Suite.scala": shim_suite("350", "sameMinor", "S350Suite")})
        self.assertEqual(self.plan(base, m350),
                         {"unit": ["example.S350Suite"], "integration": {}, "unit_shims": [["2.12", "356"], ["2.13", "350"]]})
        mat350 = gpu_matrix(self.root, ["unit", "integration"], base, m350)["include"]
        self.assertEqual([(r["group"], [s["shim"] for s in r["shims"]], r.get("targets")) for r in mat350],
                         [("unit-212-1", ["356"], ["example.S350Suite"]), ("unit-213-2", ["350"], ["example.S350Suite"])])

        # A/D shadowing along real inheritance (330 -> 340): adding a spark340 override of a spark330
        # carryForward:all file changes only 2.12/340, and deleting it reverts only 2.12/340.
        shadow_base = self.commit_from(base, {
            "tests/src/test/spark330/scala/example/Shadowed.scala": shim_suite("330", "all", "Shadowed"),
        })
        shadow_added = self.commit_from(shadow_base, {
            "tests/src/test/spark340/scala/example/Shadowed.scala": shim_suite("340", "sameMinor", "Shadowed", " // 340"),
        })
        self.assertEqual(self.plan(shadow_base, shadow_added),
                         {"unit": None, "integration": {}, "unit_shims": [["2.12", "340"]]})
        shadow_deleted = self.commit_from(shadow_added, {
            "tests/src/test/spark340/scala/example/Shadowed.scala": None,
        })
        self.assertEqual(self.plan(shadow_added, shadow_deleted),
                         {"unit": None, "integration": {}, "unit_shims": [["2.12", "340"]]})

        # Unrepresented shim (spark500 carryForward:none) fails safe to all UT shims (None).
        m500 = self.commit_from(base, {"tests/src/test/spark500/scala/example/S500Suite.scala": shim_suite("500", "none", "S500Suite")})
        self.assertEqual(self.plan(base, m500), {"unit": None, "integration": {}})

    def test_it_impact_private_helper_importers_special_phases_and_unknown_decorators(self):
        priv_path = "integration_tests/src/main/python/private_helper_test.py"
        priv_src = (
            "import pytest\n\n"
            "_FACTOR = 2\n\n"
            "def _scale(x):\n    return x * _FACTOR\n\n"
            "def test_uses_scale():\n    assert _scale(3) == 6\n\n"
            "def test_independent():\n    assert 1 == 1\n"
        )
        avro_path = "integration_tests/src/main/python/avro_test.py"
        ice_path = "integration_tests/src/main/python/iceberg/iceberg_read_test.py"
        base = self.commit_from(self.base, {
            ".github/gpu-ci-suites.json": json.dumps({"suites": {"integration": {
                "shard_overrides": {
                    "impact_fixture_test.py": 2,
                    "private_helper_test.py": 1,
                    "avro_test.py": 1,
                    "iceberg/iceberg_read_test.py": 2,
                }}}}),
            priv_path: priv_src,
            avro_path: "def test_avro_read():\n    assert True\n",
            ice_path: "from marks import iceberg\n\n@iceberg\ndef test_iceberg_scan():\n    assert True\n",
        })
        # Hybrid B2: editing an existing private constant widens to whole-file [rel] for unimported files.
        priv_edit = self.commit_from(base, {
            priv_path: "import math\n" + priv_src.replace("_FACTOR = 2", "_FACTOR = 3"),
        })
        self.assertEqual(self.plan(base, priv_edit),
                         {"unit": [], "integration": {1: ["private_helper_test.py"]}})

        # Hybrid B2: brand-new _private constant + helper absent from base stays node-level.
        brand_new_priv = self.commit_from(base, {
            priv_path: (
                "import math\n" + priv_src + "\n_NEW_LIMIT = 42\n\n"
                "def _new_helper(v):\n    return v + _NEW_LIMIT\n\n"
                "def test_uses_new_priv():\n    assert _new_helper(1) == 43\n"
            ),
        })
        self.assertEqual(self.plan(base, brand_new_priv),
                         {"unit": [], "integration": {1: ["private_helper_test.py::test_uses_new_priv"]}})

        # Hybrid B2: brand-new public helper (non-_ prefix) widens to whole-file [rel].
        new_pub_helper = self.commit_from(base, {
            priv_path: (
                priv_src + "\ndef public_helper(v):\n    return v + 1\n\n"
                "def test_uses_pub():\n    assert public_helper(1) == 2\n"
            ),
        })
        self.assertEqual(self.plan(base, new_pub_helper),
                         {"unit": [], "integration": {1: ["private_helper_test.py"]}})

        # Reverse-importer widening on module-level helper edit -> full IT (unit stays []).
        imp_base = self.commit_from(base, {
            "integration_tests/src/main/python/consumer_test.py": "from private_helper_test import _scale\n",
        })
        imp_edit = self.commit_from(imp_base, {priv_path: priv_src.replace("_FACTOR = 2", "_FACTOR = 4")})
        self.assertEqual(self.plan(imp_base, imp_edit), {"unit": [], "integration": None})

        # Special-phase shard routing: avro_test.py -> {1: None}; iceberg/*_test.py -> {2: None}.
        self.assertEqual(self.plan(base, self.commit_from(base, {avro_path: "def test_avro_read():\n    assert 1 == 1\n"})),
                         {"unit": [], "integration": {1: None}})
        self.assertEqual(self.plan(base, self.commit_from(base, {ice_path: "from marks import iceberg\n\n@iceberg\ndef test_iceberg_scan():\n    assert 1 == 1\n"})),
                         {"unit": [], "integration": {2: None}})

        # Cross-shard special marker (@tz_sensitive_test is shard 1, file is shard 2) -> full IT.
        tz_edit = self.commit_from(base, {
            self.python: self.cases + "\n@tz_sensitive_test\ndef test_tz_case():\n    assert True\n",
        })
        self.assertEqual(self.plan(base, tz_edit), {"unit": [], "integration": None})

        # Phase-only marker (@unity_catalog -> shard 1) on shard 2 file routes cleanly to shard 1 full.
        uc_edit = self.commit_from(base, {
            self.python: self.cases + "\n@unity_catalog\ndef test_uc_case():\n    assert True\n",
        })
        self.assertEqual(self.plan(base, uc_edit), {"unit": [], "integration": {1: None}})

        # Unknown decorator fails closed to full IT (still without widening UT).
        unk_edit = self.commit_from(base, {
            self.python: self.cases + "\n@custom_unknown_mark\ndef test_custom():\n    assert True\n",
        })
        self.assertEqual(self.plan(base, unk_edit), {"unit": [], "integration": None})

        # Hybrid B2: editing an existing _FACTOR constant widens to whole-file [rel], covering outer reads safely.
        scope_path = "integration_tests/src/main/python/scope_shadow_test.py"
        scope_src = (
            "_FACTOR = 2\n\n"
            "def test_reads_and_comp():\n"
            "    outer = _FACTOR\n"
            "    ys = [_FACTOR for _FACTOR in [1, 2]]\n"
            "    assert outer and ys\n\n"
            "def test_reads_and_nested():\n"
            "    outer = _FACTOR\n"
            "    def inner(_FACTOR):\n"
            "        return _FACTOR\n"
            "    assert inner(outer)\n\n"
            "def test_unrelated():\n"
            "    assert 1 == 1\n"
        )
        scope_base = self.commit_from(base, {
            ".github/gpu-ci-suites.json": json.dumps({"suites": {"integration": {"shard_overrides": {
                "scope_shadow_test.py": 1, "deleted_caller_test.py": 1}}}}),
            scope_path: scope_src,
        })
        scope_edit = self.commit_from(scope_base, {scope_path: scope_src.replace("_FACTOR = 2", "_FACTOR = 5")})
        self.assertEqual(self.plan(scope_base, scope_edit), {
            "unit": [],
            "integration": {1: ["scope_shadow_test.py"]},
        })

        # Hybrid B2: deleting a test widens to whole-file [rel] (for unimported files), covering surviving callers.
        del_path = "integration_tests/src/main/python/deleted_caller_test.py"
        del_src = (
            "_BASE = 1\n\n"
            "def test_a():\n"
            "    return _BASE\n\n"
            "def test_b():\n"
            "    assert test_a() == 1\n\n"
            "def test_c():\n"
            "    assert 1 == 1\n"
        )
        del_base = self.commit_from(scope_base, {del_path: del_src})
        # Case 1: non-test code unchanged; delete test_a and edit test_c -> whole-file [rel].
        del_edit = self.commit_from(del_base, {
            del_path: (
                "_BASE = 1\n\n"
                "def test_b():\n"
                "    assert test_a() == 1\n\n"
                "def test_c():\n"
                "    assert 2 == 2\n"
            ),
        })
        self.assertEqual(self.plan(del_base, del_edit), {
            "unit": [],
            "integration": {1: ["deleted_caller_test.py"]},
        })
        # Case 2: private-helper edit + delete test_a + edit test_c -> whole-file [rel].
        del_priv_edit = self.commit_from(del_base, {
            del_path: (
                "_BASE = 2\n\n"
                "def test_b():\n"
                "    assert test_a() == 1\n\n"
                "def test_c():\n"
                "    assert 2 == 2\n"
            ),
        })
        self.assertEqual(self.plan(del_base, del_priv_edit), {
            "unit": [],
            "integration": {1: ["deleted_caller_test.py"]},
        })

    def test_it_py_target_validation_and_junit_per_target_verification(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp)
            (root / ".github").mkdir()
            (root / ".github/gpu-ci-suites.json").write_text(json.dumps({"suites": {"integration": {
                "shard_overrides": {"alpha_test.py": 1, "sub/beta_test.py": 1, "other_test.py": 2}}}}))
            test_root = root / gpu_it.TEST_ROOT
            (test_root / "sub").mkdir(parents=True)
            (test_root / "alpha_test.py").write_text("def test_one(): pass\n")
            (test_root / "sub/beta_test.py").write_text("def test_two(): pass\n")
            (test_root / "other_test.py").write_text("def test_three(): pass\n")
            gpu_it.shard_overrides.cache_clear()

            valid = ["alpha_test.py::test_one", "sub/beta_test.py"]
            with patch.dict(os.environ, TARGETS_JSON=json.dumps(valid)):
                self.assertEqual(gpu_it.targets(1), valid)
            for bad in ("[]", '["../alpha_test.py"]', '["alpha_test.py", "alpha_test.py"]',
                        '["missing_test.py"]', '["other_test.py"]'):
                with self.subTest(bad=bad), patch.dict(os.environ, TARGETS_JSON=bad), self.assertRaises(ValueError):
                    gpu_it.targets(1)

            def run_collect(xml_body, targets_list, *, reduced="false", phase="targeted"):
                target = root / "target"
                out = root / "out"
                run_dir = target / "run_dir-1"
                if target.exists():
                    for p in run_dir.glob("*"):
                        p.unlink()
                run_dir.mkdir(parents=True, exist_ok=True)
                out.mkdir(parents=True, exist_ok=True)
                before = root / "before.txt"
                before.write_text("")
                (run_dir / "TEST-pytest-1.xml").write_text(f"<testsuite>{xml_body}</testsuite>")
                env = {"IT_SHARD": "1", "REDUCED_IT": reduced}
                if targets_list is not None:
                    env["TARGETS_JSON"] = json.dumps(targets_list)
                with patch.dict(os.environ, env):
                    return gpu_it.collect(target, out, phase, before)

            # Satisfied node + file target -> returns None.
            ok_xml = (
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one[0]"/>'
                '<testcase classname="integration_tests.src.main.python.sub.beta_test" name="test_two"/>'
            )
            self.assertIsNone(run_collect(ok_xml, valid))
            # Cross-file zero-execution target -> exit 42 when REDUCED_IT=false, exit 0 when REDUCED_IT=true.
            skip_xml = (
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                '<testcase classname="integration_tests.src.main.python.sub.beta_test" name="test_two"/>'
            )
            self.assertEqual(run_collect(skip_xml, valid, reduced="false"), 42)
            self.assertEqual(run_collect(skip_xml, valid, reduced="true"), 0)
            # Same-file partial skip: another requested target in alpha_test.py executed -> exit 0 (no fallback).
            same_file_targets = ["alpha_test.py::test_one", "alpha_test.py::test_two", "sub/beta_test.py"]
            same_file_xml = (
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_two"/>'
                '<testcase classname="integration_tests.src.main.python.sub.beta_test" name="test_two"/>'
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(run_collect(same_file_xml, same_file_targets, reduced="false"), 0)
            self.assertIn("alpha_test.py::test_one", buf.getvalue())
            self.assertIn("skipping full-shard fallback", buf.getvalue())
            self.assertEqual(run_collect(same_file_xml, same_file_targets, reduced="true"), 0)
            # Mixed cross-file: alpha_test.py partially skipped (satisfied), sub/beta_test.py zero-execution -> exit 42 naming only beta.
            mixed_cross_xml = (
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_two"/>'
                '<testcase classname="integration_tests.src.main.python.sub.beta_test" name="test_two"><skipped/></testcase>'
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(run_collect(mixed_cross_xml, same_file_targets, reduced="false"), 42)
            self.assertIn("zero executed targets in file(s) (sub/beta_test.py): sub/beta_test.py", buf.getvalue())
            self.assertNotIn("alpha_test.py::test_one", buf.getvalue())
            # Parametrized partial skip -> None (no fallback).
            param_skip_xml = (
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one[0]"><skipped/></testcase>'
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one[1]"/>'
            )
            self.assertIsNone(run_collect(param_skip_xml, ["alpha_test.py::test_one"], reduced="false"))
            # Unrelated passing test in the same file must NOT rescue a skipped requested node target.
            unrelated_xml = (
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_unrelated"/>'
            )
            self.assertEqual(run_collect(unrelated_xml, ["alpha_test.py::test_one"], reduced="false"), 42)
            self.assertEqual(run_collect(unrelated_xml, ["alpha_test.py::test_one"], reduced="true"), 0)
            # Partial skip with failure or missing target still hard-fails even with REDUCED_IT=true.
            for reduced in ("false", "true"):
                with self.subTest(partial_fail=reduced):
                    with self.assertRaisesRegex(ValueError, "missing targets"):
                        run_collect(
                            '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                            '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_two"/>',
                            ["alpha_test.py::test_one", "alpha_test.py::test_two", "alpha_test.py::test_missing"],
                            reduced=reduced,
                        )
                    with self.assertRaisesRegex(ValueError, "failed"):
                        run_collect(
                            '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                            '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_two"/>'
                            '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_bad"><failure/></testcase>',
                            ["alpha_test.py::test_one", "alpha_test.py::test_two", "alpha_test.py::test_bad"],
                            reduced=reduced,
                        )
            # Missing target, failure, error, and full-shard all-skipped still hard-fail even with REDUCED_IT=true.
            for reduced in ("false", "true"):
                with self.subTest(reduced=reduced):
                    with self.assertRaisesRegex(ValueError, "missing targets"):
                        run_collect('<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"/>',
                                    valid, reduced=reduced)
                    fail_xml = (
                        '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><failure/></testcase>'
                        '<testcase classname="integration_tests.src.main.python.sub.beta_test" name="test_two"/>'
                    )
                    with self.assertRaisesRegex(ValueError, "failed"):
                        run_collect(fail_xml, valid, reduced=reduced)
                    err_xml = (
                        '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><error/></testcase>'
                        '<testcase classname="integration_tests.src.main.python.sub.beta_test" name="test_two"/>'
                    )
                    with self.assertRaisesRegex(ValueError, "failed"):
                        run_collect(err_xml, valid, reduced=reduced)
                    all_skip = '<testcase classname="integration_tests.src.main.python.alpha_test" name="test_one"><skipped/></testcase>'
                    with self.assertRaisesRegex(ValueError, "no executed"):
                        run_collect(all_skip, None, reduced=reduced, phase="full")

    def test_databricks_delta_only_single_dbr_and_title_override(self):
        repo = source.HERE.parents[2]
        db_select = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        # Seed a realistic scala2.13/pom.xml + two DBR providers + delta-spark400db173/410db183 POMs from live repo.
        seed_files = [
            "scala2.13/pom.xml",
            "sql-plugin/src/main/spark400db173/scala/com/nvidia/spark/rapids/shims/spark400db173/SparkShimServiceProvider.scala",
            "sql-plugin/src/main/spark410db183/scala/com/nvidia/spark/rapids/shims/spark410db183/SparkShimServiceProvider.scala",
            "delta-lake/delta-spark400db173/pom.xml",
            "delta-lake/delta-spark410db183/pom.xml",
            "scala2.13/delta-lake/delta-spark400db173/pom.xml",
            "scala2.13/delta-lake/delta-spark410db183/pom.xml",
        ]
        base = self.commit_from(self.base, {p: (repo / p).read_text() for p in seed_files if (repo / p).is_file()})

        def run_db(files, title="Fix Delta"):
            head = self.commit_from(base, files)
            merge = self.make_merge(base, head)
            plan = db_select(self.root, base, head, merge, title)
            versions = json.dumps({"17.3": "4.0.0", "18.3": "4.1.0"})
            with patch.object(subprocess, "check_output", side_effect=[json.dumps(plan).encode(), versions.encode()]):
                rows = source.db_rows(self.root, dict(base=base, head=head, merge=merge, policy=source.title_policy(title)), title)
            return plan, rows

        # Pure delta-lake/common edit -> DELTA_LAKE_ONLY across both DBRs (db-17.3-delta, db-18.3-delta).
        plan, rows = run_db({"delta-lake/common/src/main/scala/DeltaOpt.scala": "object DeltaOpt\n"})
        self.assertEqual((plan["run"], plan["modes"], plan["runtimes"]), (True, ["DELTA_LAKE_ONLY"], None))
        self.assertEqual([r["group"] for r in rows], ["db-17.3-delta", "db-18.3-delta"])

        # Pure @delta_lake test file -> DELTA_LAKE_ONLY + targeted file.
        plan, rows = run_db({"integration_tests/src/main/python/delta_lake_test.py": "@delta_lake\ndef test_d(): pass\n"})
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]),
                         (True, ["DELTA_LAKE_ONLY"], ["delta_lake_test.py"]))
        self.assertEqual([r["targets"] for r in rows], [["delta_lake_test.py"], ["delta_lake_test.py"]])

        # Mixed marked + unmarked file (like delta_lake_write_test.py):
        # whole-file addition stays CI_PART1/2; editing only a @delta_lake function narrows to DELTA_LAKE_ONLY + target;
        # editing only an unmarked function narrows to TARGETED + target; editing both stays CI_PART1/2.
        mixed_base = self.commit_from(base, {
            "integration_tests/src/main/python/delta_lake_write_test.py": (
                "@delta_lake\ndef test_d():\n    assert 1 == 1\n\n"
                "def test_is_spark_356_or_later():\n    assert True\n"
            ),
        })
        plan, _ = run_db({
            "integration_tests/src/main/python/delta_lake_write_test.py": (
                "@delta_lake\ndef test_d(): pass\n\ndef test_is_spark_356_or_later(): pass\n"
            ),
        })
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["CI_PART1", "CI_PART2"], None))

        m_delta_fn = self.commit_from(mixed_base, {
            "integration_tests/src/main/python/delta_lake_write_test.py": (
                "@delta_lake\ndef test_d():\n    assert 2 == 2\n\n"
                "def test_is_spark_356_or_later():\n    assert True\n"
            ),
        })
        p_delta_fn = db_select(self.root, mixed_base, m_delta_fn, self.make_merge(mixed_base, m_delta_fn), "Edit delta fn [databricks]")
        self.assertEqual((p_delta_fn["run"], p_delta_fn["modes"], p_delta_fn["targets"]),
                         (True, ["DELTA_LAKE_ONLY"], ["delta_lake_write_test.py::test_d"]))

        m_unmarked_fn = self.commit_from(mixed_base, {
            "integration_tests/src/main/python/delta_lake_write_test.py": (
                "@delta_lake\ndef test_d():\n    assert 1 == 1\n\n"
                "def test_is_spark_356_or_later():\n    assert 1 == 1\n"
            ),
        })
        p_unmarked_fn = db_select(self.root, mixed_base, m_unmarked_fn, self.make_merge(mixed_base, m_unmarked_fn), "Edit unmarked fn [databricks]")
        self.assertEqual((p_unmarked_fn["run"], p_unmarked_fn["modes"], p_unmarked_fn["targets"]),
                         (True, ["TARGETED"], ["delta_lake_write_test.py::test_is_spark_356_or_later"]))

        m_both_fn = self.commit_from(mixed_base, {
            "integration_tests/src/main/python/delta_lake_write_test.py": (
                "@delta_lake\ndef test_d():\n    assert 3 == 3\n\n"
                "def test_is_spark_356_or_later():\n    assert 3 == 3\n"
            ),
        })
        p_both_fn = db_select(self.root, mixed_base, m_both_fn, self.make_merge(mixed_base, m_both_fn), "Edit both [databricks]")
        self.assertEqual((p_both_fn["run"], p_both_fn["modes"], p_both_fn["targets"]),
                         (True, ["CI_PART1", "CI_PART2"], None))

        # source.validate_targets enforces MAX_TARGETS = 256 (matching workload_v2).
        max_targets = [f"t_{i}_test.py" for i in range(256)]
        self.assertEqual(len(source.validate_targets(max_targets, "TARGETED")), 256)
        with self.assertRaises(ValueError):
            source.validate_targets(max_targets + ["t_256_test.py"], "TARGETED")

        # PR merge ignore_paths controls Databricks selection: absent on merge -> triggers; added in PR -> skips.
        narrow_rules = {
            **json.loads((source.HERE.parent / "gpu-ci/impact-rules.json").read_text()),
            "ignore_paths": ["*.md"],
        }
        narrow_base = self.commit_from(base, {
            ".github/workflows/gpu-ci/impact-rules.json": json.dumps(narrow_rules),
        })
        png_head = self.commit_from(narrow_base, {"docs/databricks.png": "png\n"})
        png_merge = self.make_merge(narrow_base, png_head)
        plan = db_select(self.root, narrow_base, png_head, png_merge, "Touch Databricks image")
        self.assertEqual((plan["run"], plan["modes"]), (True, ["CI_PART1", "CI_PART2"]))
        png_ignored_head = self.commit_from(narrow_base, {
            ".github/workflows/gpu-ci/impact-rules.json": json.dumps({
                **narrow_rules,
                "ignore_paths": ["*.md", "*.png"],
            }),
            "docs/databricks.png": "png\n",
        })
        png_ignored_merge = self.make_merge(narrow_base, png_ignored_head)
        self.assertFalse(db_select(self.root, narrow_base, png_ignored_head, png_ignored_merge,
                                   "Ignore Databricks image")["run"])

        # delta_lake_utils.py alone does not trigger DB; combined with delta-lake/ widens to CI_PART1/2 (not DELTA_LAKE_ONLY).
        plan, rows = run_db({"integration_tests/src/main/python/delta_lake_utils.py": "x = 1\n"})
        self.assertFalse(plan["run"])
        self.assertEqual(rows, [])
        plan, _ = run_db({
            "delta-lake/common/src/main/scala/DeltaOpt.scala": "object DeltaOpt\n",
            "integration_tests/src/main/python/delta_lake_utils.py": "x = 1\n",
        })
        self.assertEqual((plan["run"], plan["modes"]), (True, ["CI_PART1", "CI_PART2"]))

        # Unmarked delta_lake_utils_test.py triggers DB (via include_regex) and narrows to TARGETED (not DELTA_LAKE_ONLY).
        plan, rows = run_db({"integration_tests/src/main/python/delta_lake_utils_test.py": "def test_u(): pass\n"})
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]),
                         (True, ["TARGETED"], ["delta_lake_utils_test.py"]))
        self.assertEqual([r["group"] for r in rows], ["db-17.3-targeted", "db-18.3-targeted"])

        # Single-DBR Delta module (delta-spark410db183) -> DELTA_LAKE_ONLY on 18.3 only (1 cell: db-18.3-delta).
        plan, rows = run_db({"delta-lake/delta-spark410db183/src/main/scala/Tx183.scala": "object Tx183\n"})
        self.assertEqual((plan["run"], plan["modes"], plan["runtimes"]), (True, ["DELTA_LAKE_ONLY"], ["18.3"]))
        self.assertEqual([r["group"] for r in rows], ["db-18.3-delta"])

        # Single-DBR sql-plugin shim (410db183 exact) -> CI_PART1/2 on 18.3 only (2 cells).
        shim_183 = (
            '/*** spark-rapids-shim-json-lines\n{"spark":["410db183"],"carryForward":"none"}\n'
            'spark-rapids-shim-json-lines ***/\npackage example\nobject Compat183\n'
        )
        plan, rows = run_db({"sql-plugin/src/main/spark410db183/scala/example/Compat183.scala": shim_183})
        self.assertEqual((plan["run"], plan["modes"], plan["runtimes"]), (True, ["CI_PART1", "CI_PART2"], ["18.3"]))
        self.assertEqual([r["group"] for r in rows], ["db-18.3-part1", "db-18.3-part2"])

        # Smart [databricks] selection retains mode/runtime/target narrowing instead of forcing 4 full cells:
        # 1) single-DBR Delta file + [databricks] still narrows to DELTA_LAKE_ONLY on 18.3.
        plan, rows = run_db({"delta-lake/delta-spark410db183/src/main/scala/Tx183.scala": "object Tx183\n"},
                            title="Fix Delta [databricks]")
        self.assertEqual((plan["run"], plan["modes"], plan["runtimes"], plan["targets"]),
                         (True, ["DELTA_LAKE_ONLY"], ["18.3"], None))
        self.assertEqual([r["group"] for r in rows], ["db-18.3-delta"])

        # 2) Pure Python IT file + [databricks] -> TARGETED (node-level) or DELTA_LAKE_ONLY+targets.
        smart_base = self.commit_from(base, {
            "integration_tests/src/main/python/cast_test.py": "def test_c():\n    assert 1 == 1\n\ndef test_other():\n    assert 2 == 2\n",
            "integration_tests/src/main/python/delta_lake_test.py": "@delta_lake\ndef test_d():\n    assert 1 == 1\n\n@delta_lake\ndef test_d2():\n    assert 2 == 2\n",
            "integration_tests/src/main/python/cache_test.py": "def test_cache():\n    assert 1 == 1\n",
            "integration_tests/src/main/python/pyarrow_custom_test.py": "@pytest.mark.pyarrow_test\ndef test_pa():\n    assert 1 == 1\n",
        })
        def run_db_from(parent, files, title):
            head = self.commit_from(parent, files)
            merge = self.make_merge(parent, head)
            plan = db_select(self.root, parent, head, merge, title)
            versions = json.dumps({"17.3": "4.0.0", "18.3": "4.1.0"})
            with patch.object(subprocess, "check_output", side_effect=[json.dumps(plan).encode(), versions.encode()]):
                rows = source.db_rows(self.root, dict(base=parent, head=head, merge=merge, policy=source.title_policy(title)), title)
            return plan, rows

        plan, rows = run_db_from(smart_base, {
            "integration_tests/src/main/python/delta_lake_test.py": "@delta_lake\ndef test_d():\n    assert 3 == 3\n\n@delta_lake\ndef test_d2():\n    assert 2 == 2\n",
        }, "Tweak delta test [databricks]")
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]),
                         (True, ["DELTA_LAKE_ONLY"], ["delta_lake_test.py::test_d"]))
        self.assertEqual([(r["group"], r.get("targets")) for r in rows],
                         [("db-17.3-delta", ["delta_lake_test.py::test_d"]), ("db-18.3-delta", ["delta_lake_test.py::test_d"])])

        plan, rows = run_db_from(smart_base, {
            "integration_tests/src/main/python/cast_test.py": "def test_c():\n    assert 3 == 3\n\ndef test_other():\n    assert 2 == 2\n",
        }, "Tweak cast test [databricks]")
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]),
                         (True, ["TARGETED"], ["cast_test.py::test_c"]))
        self.assertEqual([(r["group"], r.get("targets")) for r in rows],
                         [("db-17.3-targeted", ["cast_test.py::test_c"]), ("db-18.3-targeted", ["cast_test.py::test_c"])])

        # 3) UT-only + [databricks] -> BUILD_ONLY (targets=None, group=db-*-build);
        # docs-only/workflow-only + [databricks] (effective=[]) keeps full CI_PART1/2 so explicit [databricks] can still run tests.
        plan, rows = run_db_from(
            smart_base, {"tests/src/test/scala/example/OnlyUtSuite.scala": "object OnlyUtSuite\n"}, "UT-only [databricks]"
        )
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["BUILD_ONLY"], None))
        self.assertEqual([r["group"] for r in rows], ["db-17.3-build", "db-18.3-build"])
        self.assertTrue(all("targets" not in r for r in rows))
        plan_doc, _ = run_db_from(smart_base, {"README.md": "doc update\n"}, "docs-only [databricks]")
        self.assertEqual((plan_doc["run"], plan_doc["modes"], plan_doc["targets"]), (True, ["CI_PART1", "CI_PART2"], None))

        # 4) Product code, excluded files (cache_test.py), and excluded markers (@pyarrow_test) + [databricks] -> full CI_PART1/2.
        for label, files in (
            ("product code", {"sql-plugin/src/main/scala/com/nvidia/spark/rapids/Prod.scala": "object Prod\n"}),
            ("excluded file", {"integration_tests/src/main/python/cache_test.py": "def test_cache():\n    assert 2 == 2\n"}),
            ("excluded marker", {"integration_tests/src/main/python/pyarrow_custom_test.py": "@pytest.mark.pyarrow_test\ndef test_pa():\n    assert 2 == 2\n"}),
        ):
            with self.subTest(full_fallback=label):
                plan, rows = run_db_from(smart_base, files, f"{label} [databricks]")
                self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["CI_PART1", "CI_PART2"], None))
                self.assertEqual([r["group"] for r in rows], ["db-17.3-part1", "db-17.3-part2", "db-18.3-part1", "db-18.3-part2"])

        # 5) Older base (like 4d9ae1bb11) lacking cluster.targeted / build_only_prefixes fails closed to no TARGETED / BUILD_ONLY.
        pre_followup_paths = json.loads((repo / select_impact.DB_RULES_PATH).read_text())
        pre_followup_paths["cluster"].pop("targeted", None)
        pre_followup_paths["cluster"].pop("build_only_prefixes", None)
        old_db_base = self.commit_from(smart_base, {select_impact.DB_RULES_PATH: json.dumps(pre_followup_paths)})
        plan, _ = run_db_from(old_db_base, {
            "integration_tests/src/main/python/cast_test.py": "def test_c():\n    assert 4 == 4\n\ndef test_other():\n    assert 2 == 2\n",
        }, "Cast on old base [databricks]")
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["CI_PART1", "CI_PART2"], None))
        plan, _ = run_db_from(old_db_base, {"tests/src/test/scala/example/OnlyUtSuite.scala": "object OnlyUtSuite\n"},
                              "UT on old base [databricks]")
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["CI_PART1", "CI_PART2"], None))
        plan, _ = run_db_from(old_db_base, {
            "integration_tests/src/main/python/delta_lake_test.py": "@delta_lake\ndef test_d():\n    assert 4 == 4\n\n@delta_lake\ndef test_d2():\n    assert 2 == 2\n",
        }, "Delta on old base")
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["DELTA_LAKE_ONLY"], None))

    def test_config_driven_rules_work_without_script_edits(self):
        repo = source.HERE.parents[2]
        rules = json.loads((repo / select_impact.RULES_PATH).read_text())
        # Add a custom module_route, ut_rules.full_only_suites entry, and it_special_phases file purely via JSON.
        custom_rules = json.loads(json.dumps(rules))
        custom_rules["path_owners"]["custom-mod/**"] = "custom_route"
        custom_rules["module_routes"]["custom_route"] = {
            "unit": "full",
            "integration": {"shard": 1, "scalas": ["2.12"]},
        }
        custom_rules["ut_rules"]["full_only_suites"].append("ImpactFixtureSuite")
        custom_rules["it_special_phases"]["files"][Path(self.python).name] = 2

        custom_base = self.commit_from(self.base, {
            select_impact.RULES_PATH: json.dumps(custom_rules),
        })
        # Custom module route activates purely from JSON.
        self.assertEqual(
            self.plan(custom_base, self.commit_from(custom_base, {"custom-mod/src/A.scala": "object A\n"})),
            {"unit": None, "integration": {1: None}, "integration_scalas": ["2.12"]},
        )
        # Adding ImpactFixtureSuite to ut_rules.full_only_suites widens its edits to full UT (0 IT).
        self.assertEqual(
            self.plan(custom_base, self.commit_from(custom_base, {
                self.scala: self.suite.replace("1 == 1", "2 == 2"),
            })),
            {"unit": None, "integration": {}},
        )
        # Adding self.python to it_special_phases.files routes edits to shard 2 full (0 UT).
        self.assertEqual(
            self.plan(custom_base, self.commit_from(custom_base, {
                self.python: self.cases + "\ndef test_extra_special():\n    assert True\n",
            })),
            {"unit": [], "integration": {2: None}},
        )

        # Same-PR config + code edit takes effect immediately from merge (without landing on base first).
        self.assertEqual(
            self.plan(self.base, self.commit_from(self.base, {
                select_impact.RULES_PATH: json.dumps(custom_rules),
                "custom-mod/src/A.scala": "object A\n",
            })),
            {"unit": None, "integration": {1: None}, "integration_scalas": ["2.12"]},
        )
        # True 4-key merge impact-rules.json (without ut_rules/it_special_phases) fails closed without reading local disk.
        four_key_rules = {k: rules[k] for k in select_impact.REQUIRED_RULE_KEYS}
        four_key_base = self.commit_from(self.base, {select_impact.RULES_PATH: json.dumps(four_key_rules)})
        self.assertEqual(
            self.plan(four_key_base, self.commit_from(four_key_base, {
                self.scala: self.suite.replace("1 == 1", "2 == 2"),
            })),
            self.full,
        )
        self.assertEqual(
            self.plan(four_key_base, self.commit_from(four_key_base, {
                self.python: self.cases.replace("2 * value", "value * 2"),
            })),
            self.full,
        )

        # Old 2-key paths.json (without delta_only/single_runtime) fails closed to full CI_PART1/2 & all runtimes,
        # while a PR adding delta_only/single_runtime on merge activates them immediately.
        db_select = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        full_paths = json.loads((repo / select_impact.DB_RULES_PATH).read_text())
        old_paths = json.loads(json.dumps(full_paths))
        old_paths["cluster"] = {
            "exclusive_files": old_paths["cluster"]["exclusive_files"],
            "include_regex": old_paths["cluster"]["include_regex"],
        }
        old_db_base = self.commit_from(self.base, {
            select_impact.DB_RULES_PATH: json.dumps(old_paths),
        })
        delta_head = self.commit_from(old_db_base, {"delta-lake/delta-spark410db183/src/main/scala/Tx.scala": "object Tx\n"})
        delta_merge = self.make_merge(old_db_base, delta_head)
        plan = db_select(self.root, old_db_base, delta_head, delta_merge, "Fix Delta")
        self.assertEqual((plan["run"], plan["modes"], plan["runtimes"]), (True, ["CI_PART1", "CI_PART2"], None))
        delta_with_rules_head = self.commit_from(old_db_base, {
            select_impact.DB_RULES_PATH: json.dumps(full_paths),
            "delta-lake/delta-spark410db183/src/main/scala/Tx.scala": "object Tx\n",
        })
        delta_with_rules_merge = self.make_merge(old_db_base, delta_with_rules_head)
        plan = db_select(self.root, old_db_base, delta_with_rules_head, delta_with_rules_merge, "Enable Delta rules")
        self.assertEqual((plan["run"], plan["modes"]), (True, ["DELTA_LAKE_ONLY"]))
        # With Databricks shim POM/provider metadata, adding single_runtime on merge narrows runtimes immediately.
        repo = source.HERE.parents[2]
        dbr_seed = [
            "scala2.13/pom.xml",
            "sql-plugin/src/main/spark400db173/scala/com/nvidia/spark/rapids/shims/spark400db173/SparkShimServiceProvider.scala",
            "sql-plugin/src/main/spark410db183/scala/com/nvidia/spark/rapids/shims/spark410db183/SparkShimServiceProvider.scala",
            "delta-lake/delta-spark400db173/pom.xml",
            "delta-lake/delta-spark410db183/pom.xml",
            "scala2.13/delta-lake/delta-spark400db173/pom.xml",
            "scala2.13/delta-lake/delta-spark410db183/pom.xml",
        ]
        dbr_old_base = self.commit_from(old_db_base, {p: (repo / p).read_text() for p in dbr_seed if (repo / p).is_file()})
        dbr_head = self.commit_from(dbr_old_base, {
            select_impact.DB_RULES_PATH: json.dumps(full_paths),
            "delta-lake/delta-spark410db183/src/main/scala/Tx.scala": "object Tx\n",
        })
        dbr_merge = self.make_merge(dbr_old_base, dbr_head)
        plan = db_select(self.root, dbr_old_base, dbr_head, dbr_merge, "Enable single runtime")
        self.assertEqual((plan["run"], plan["modes"], plan["runtimes"]), (True, ["DELTA_LAKE_ONLY"], ["18.3"]))
        # Four-key merge impact-rules.json (missing it_special_phases) fails closed on Databricks targeted selection.
        four_key_db_base = self.commit_from(four_key_base, {
            "integration_tests/src/main/python/cast_test.py": "def test_c():\n    assert 1 == 1\n",
        })
        cast_head = self.commit_from(four_key_db_base, {
            "integration_tests/src/main/python/cast_test.py": "def test_c():\n    assert 2 == 2\n",
        })
        cast_merge = self.make_merge(four_key_db_base, cast_head)
        plan = db_select(self.root, four_key_db_base, cast_head, cast_merge, "Cast tweak [databricks]")
        self.assertEqual((plan["run"], plan["modes"], plan["targets"]), (True, ["CI_PART1", "CI_PART2"], None))

    def test_impact_config_or_detector_failure_downgrades_to_defaults(self):
        # Corrupt impact-rules.json on base -> standalone downgrades to full UT + full IT (never fails CI).
        corrupt_base = self.commit_from(self.base, {select_impact.RULES_PATH: "{not valid json"})
        corrupt_edit = self.commit_from(corrupt_base, {self.python: self.cases + "\n# edit\n"})
        self.assertEqual(self.plan(corrupt_base, corrupt_edit), self.full)

        # Unexpected detector crash inside select_impact -> groups.py downgrades to full default 8 lanes.
        repo = source.HERE.parents[2]
        full_groups = gpu_matrix(repo, ["unit", "integration"])["include"]
        with patch.object(select_impact, "select_impact", side_effect=RuntimeError("boom")):
            downgraded = gpu_matrix(repo, ["unit", "integration"], self.base, corrupt_edit)["include"]
        self.assertEqual(downgraded, full_groups)

        # Corrupt base paths.json -> Databricks select downgrades to full default CI_PART1 + CI_PART2 on all runtimes.
        db_select = runpy.run_path(str(source.HERE / "select-impact.py"))["select"]
        bad_db_base = self.commit_from(self.base, {select_impact.DB_RULES_PATH: "{broken json"})
        doc_head = self.commit_from(bad_db_base, {"README.md": "doc\n"})
        doc_merge = self.make_merge(bad_db_base, doc_head)
        plan = db_select(self.root, bad_db_base, doc_head, doc_merge, "Doc edit")
        self.assertEqual(
            (plan["run"], plan["reason"], plan["modes"], plan["runtimes"]),
            (True, "impact-fallback", ["CI_PART1", "CI_PART2"], None),
        )

    def test_impact_common_read_git_blob_and_pom_graph_oid_caching(self):
        base = self.init_catalog_repo()
        raw = impact_common.read_git_blob(self.root, base, "pom.xml")
        self.assertIn(b"<project", raw)
        self.assertIsNone(impact_common.read_git_blob(self.root, base, "does/not/exist.xml", optional=True))
        with self.assertRaises(subprocess.CalledProcessError):
            impact_common.read_git_blob(self.root, base, "does/not/exist.xml", optional=False)
        with self.assertRaisesRegex(ValueError, "Git blob too large"):
            impact_common.read_git_blob(self.root, base, "pom.xml", max_bytes=16)

        # Identical pom.xml across two commits hits the blob-OID cache without re-reading or re-parsing.
        unrelated = self.commit_from(base, {"README.md": "touched\n"})
        pom_cache = {}
        with patch.object(impact_common, "read_git_blob", wraps=impact_common.read_git_blob) as reader:
            g1 = impact_common.load_pom_graph(self.root, base, "pom.xml", cache=pom_cache)
            g2 = impact_common.load_pom_graph(self.root, unrelated, "pom.xml", cache=pom_cache)
            self.assertIs(g1, g2)
            self.assertEqual(reader.call_count, 1)
            # Editing pom.xml produces a new blob OID and triggers a fresh parse.
            edited_pom = self.commit_from(unrelated, {
                "pom.xml": (self.root / "pom.xml").read_text(encoding="utf-8") + "\n<!-- cache-miss -->\n",
            })
            g3 = impact_common.load_pom_graph(self.root, edited_pom, "pom.xml", cache=pom_cache)
            self.assertIsNot(g3, g1)
            self.assertEqual(reader.call_count, 2)
        self.assertIsNone(impact_common.load_pom_graph(self.root, base, "missing/pom.xml", cache=pom_cache, optional=True))
        with self.assertRaisesRegex(ValueError, "Missing missing/pom.xml"):
            impact_common.load_pom_graph(self.root, base, "missing/pom.xml", cache=pom_cache, optional=False)

    def test_bare_pytest_decorators_auto_expand_to_pytest_mark(self):
        expanded = it_impact._expand_decorators(["ignore_order", "parametrize", "pytest.mark.custom"])
        self.assertEqual(expanded, {
            "ignore_order", "pytest.mark.ignore_order",
            "parametrize", "pytest.mark.parametrize",
            "custom", "pytest.mark.custom",
        })
        dec_path = "integration_tests/src/main/python/dec_expand_test.py"
        dec_src = (
            "import pytest\n\n"
            "@ignore_order\n"
            "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.xfail), 2])\n"
            "def test_bare_and_qualified(x):\n"
            "    assert x > 0\n\n"
            "@pytest.mark.ignore_order\n"
            "def test_qualified_mark():\n"
            "    assert 1 == 1\n"
        )
        base = self.commit_from(self.base, {
            ".github/gpu-ci-suites.json": json.dumps({"suites": {"integration": {
                "shard_overrides": {"dec_expand_test.py": 2}}}}),
            dec_path: dec_src,
        })
        # Bare names in impact-rules.json accept both @ignore_order and @pytest.mark.ignore_order + nested xfail.
        m1 = self.commit_from(base, {dec_path: dec_src.replace("x > 0", "x >= 1")})
        self.assertEqual(self.plan(base, m1),
                         {"unit": [], "integration": {2: ["dec_expand_test.py::test_bare_and_qualified"]}})
        m2 = self.commit_from(base, {dec_path: dec_src.replace("1 == 1", "2 == 2")})
        self.assertEqual(self.plan(base, m2),
                         {"unit": [], "integration": {2: ["dec_expand_test.py::test_qualified_mark"]}})
        # Backward-compat: old-style pytest.mark.ignore_order on base also expands to bare @ignore_order.
        old_rules = json.loads((self.root / select_impact.RULES_PATH).read_text())
        old_rules["pytest_decorators"] = ["pytest.mark.ignore_order", "pytest.mark.parametrize", "pytest.mark.xfail"]
        old_base = self.commit_from(base, {select_impact.RULES_PATH: json.dumps(old_rules)})
        m3 = self.commit_from(old_base, {dec_path: dec_src.replace("x > 0", "x >= 1")})
        self.assertEqual(self.plan(old_base, m3),
                         {"unit": [], "integration": {2: ["dec_expand_test.py::test_bare_and_qualified"]}})

    def test_databricks_cluster_exclude_regex_and_merge_rules(self):
        db_mod = runpy.run_path(str(source.HERE / "select-impact.py"))
        db_select, cluster_impact = db_mod["select"], db_mod["cluster_impact"]
        # Controller cluster.exclude_regex excludes offline helper tests & unrelated .github/workflows/*
        # while preserving GPU CI coverage for runtime/execution scripts.
        self.assertFalse(cluster_impact([b"jenkins/databricks/tests/readiness_selection_test.py"]))
        self.assertFalse(cluster_impact([b".github/workflows/databricks-ci/test_source.py"]))
        self.assertFalse(cluster_impact([b".github/workflows/databricks-ci/select-impact.py"]))
        self.assertFalse(cluster_impact([b".github/workflows/databricks-cleanup.yml"]))
        self.assertTrue(cluster_impact([b"jenkins/databricks/test.sh"]))
        self.assertTrue(cluster_impact([b".github/workflows/databricks-ci/attempts.py"]))
        self.assertTrue(cluster_impact([b".github/workflows/databricks-ci/workload.py"]))
        self.assertTrue(cluster_impact([b".github/workflows/databricks-ci.yml"]))

        repo = source.HERE.parents[2]
        for path in ("jenkins/databricks/tests/readiness_selection_test.py",
                     ".github/workflows/databricks-ci/test_source.py",
                     ".github/workflows/databricks-ci/select-impact.py",
                     ".github/workflows/databricks-ci/paths.json",
                     ".github/workflows/databricks-cleanup.yml",
                     ".github/workflows/gpu-ci/impact-rules.json",
                     ".github/workflows/gpu-ci/select_impact.py",
                     ".github/workflows/auto-merge.yml"):
            with self.subTest(excluded_path=path):
                content = (repo / path).read_text() + "\n" if path.endswith(".json") else "# test edit\n"
                head = self.commit_from(self.base, {path: content})
                merge = self.make_merge(self.base, head)
                plan = db_select(self.root, self.base, head, merge, "Update workflow or helper tests")
                self.assertFalse(plan["run"])
                self.assertEqual(self.plan(self.base, merge), {"unit": [], "integration": {}})

        # Corrupting either JSON rule file in the PR merge fails closed on Databricks (and on standalone when active).
        for bad_cfg, extra_files in (
            (select_impact.RULES_PATH, {}),
            (select_impact.DB_RULES_PATH, {}),
            (select_impact.DB_RULES_PATH, {"jenkins/databricks/test.sh": "# edit\n"}),
        ):
            with self.subTest(corrupt_config=bad_cfg, extra=sorted(extra_files)):
                head = self.commit_from(self.base, {bad_cfg: "{not json", **extra_files})
                merge = self.make_merge(self.base, head)
                plan = db_select(self.root, self.base, head, merge, "Corrupt config")
                self.assertEqual((plan["run"], plan["reason"]), (True, "impact-fallback"))
                expected_standalone = {"unit": [], "integration": {}} if bad_cfg == select_impact.DB_RULES_PATH and not extra_files else self.full
                self.assertEqual(self.plan(self.base, merge), expected_standalone)

        # Live runtime workflow/controller/execution files override .github/workflows/* ignore_paths & exclude_regex.
        exec_cases = (
            (".github/workflows/gpu-premerge.yml", {"unit": None, "integration": None}, True),
            (".github/workflows/gpu-ci/copied.py", {"unit": None, "integration": None}, True),
            (".github/workflows/gpu-ci/job_receipts.py", {"unit": None, "integration": None}, True),
            (".github/workflows/databricks-ci/source.py", {"unit": None, "integration": None}, True),
            (".github/workflows/gpu-ci/standalone.py", {"unit": None, "integration": None}, True),
            (".github/workflows/gpu-ci/groups.py", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci/check-reports.py", {"unit": None, "integration": {}}, False),
            (".github/workflows/gpu-ci/it.sh", {"unit": [], "integration": None}, False),
            (".github/workflows/gpu-ci/it.py", {"unit": [], "integration": None}, False),
            (".github/workflows/gpu-ci/run-group.sh", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci/verify-group.sh", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci/build-local-image.sh", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci/cache-key.sh", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci/select-image.py", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci-worker.yml", {"unit": None, "integration": None}, False),
            (".github/workflows/gpu-ci-lane.yml", {"unit": None, "integration": None}, False),
            (".github/workflows/databricks-ci/workload.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/capture_console.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/console_filter.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/prior-cleanup.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/profiles.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/runtimes.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/submodules.sh", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci/attempts.py", {"unit": [], "integration": {}}, True),
            (".github/workflows/databricks-ci.yml", {"unit": [], "integration": {}}, True),
        )
        for path, expected_standalone, expected_db in exec_cases:
            with self.subTest(exec_script=path):
                head = self.commit_from(self.base, {path: "# runtime edit\n"})
                merge = self.make_merge(self.base, head)
                self.assertEqual(self.plan(self.base, merge), expected_standalone)
                self.assertEqual(db_select(self.root, self.base, head, merge, "Update exec script")["run"], expected_db)

        # If a PR's exclude_regex excludes a DB-only databricks_only path, standalone fails closed instead of skipping.
        paths_excl_db = json.loads((repo / select_impact.DB_RULES_PATH).read_text())
        paths_excl_db["cluster"]["exclude_regex"].append("^delta-lake/delta-spark400db173/")
        head_excl_db = self.commit_from(self.base, {
            select_impact.DB_RULES_PATH: json.dumps(paths_excl_db),
            "delta-lake/delta-spark400db173/src/main/scala/Dummy.scala": "object Dummy\n",
        })
        merge_excl_db = self.make_merge(self.base, head_excl_db)
        self.assertFalse(db_select(self.root, self.base, head_excl_db, merge_excl_db, "Exclude DB module")["run"])
        self.assertEqual(self.plan(self.base, merge_excl_db), self.full)

        # Every non-doc, non-test GPU/Databricks workflow file must be explicitly classified as live runtime or selector/offline.
        gpu_rules = json.loads((repo / select_impact.RULES_PATH).read_text())
        db_rules = json.loads((repo / select_impact.DB_RULES_PATH).read_text())
        live_files = set(gpu_rules["file_owners"]) | set(db_rules["cluster"]["execution_files"])
        selector_or_offline = {
            ".github/workflows/databricks-cleanup.yml",
            ".github/workflows/databricks-ci/cleanup-orphans.py",
            ".github/workflows/databricks-ci/paths.json",
            ".github/workflows/databricks-ci/select-impact.py",
            ".github/workflows/gpu-ci/impact-rules.json",
            ".github/workflows/gpu-ci/impact_common.py",
            ".github/workflows/gpu-ci/it_impact.py",
            ".github/workflows/gpu-ci/select-groups.sh",
            ".github/workflows/gpu-ci/select_impact.py",
            ".github/workflows/gpu-ci/ut_impact.py",
        }
        workflow_roots = [
            repo / ".github/workflows/gpu-premerge.yml",
            repo / ".github/workflows/gpu-ci-lane.yml",
            repo / ".github/workflows/gpu-ci-worker.yml",
            repo / ".github/workflows/databricks-ci.yml",
            repo / ".github/workflows/databricks-cleanup.yml",
            repo / ".github/workflows/ci-images/select.py",
            repo / ".github/workflows/ci-images/tag-baseline.py",
            *(p for d in ("gpu-ci", "databricks-ci")
              for p in (repo / ".github/workflows" / d).rglob("*")
              if p.is_file() and "__pycache__" not in p.parts
              and not p.name.endswith(".md") and not p.name.startswith("test_")),
        ]
        discovered = {p.relative_to(repo).as_posix() for p in workflow_roots}
        self.assertEqual(discovered - (live_files | selector_or_offline), set())
        self.assertEqual(live_files & selector_or_offline, set())
        for img_helper in (".github/workflows/ci-images/select.py", ".github/workflows/ci-images/tag-baseline.py"):
            head_img = self.commit_from(self.base, {img_helper: "# image selector edit\n"})
            merge_img = self.make_merge(self.base, head_img)
            self.assertEqual(self.plan(self.base, merge_img), self.full)

        # PR merge rules control cluster.exclude_regex immediately on a non-ignored path,
        # while protected exclusive/execution files still trigger Databricks.
        paths_no_excl = json.loads((repo / select_impact.DB_RULES_PATH).read_text())
        paths_no_excl["cluster"].pop("exclude_regex", None)
        no_excl_base = self.commit_from(self.base, {select_impact.DB_RULES_PATH: json.dumps(paths_no_excl)})
        non_ignored_db = "jenkins/databricks/non_ignored_helper.py"
        head_without_excl = self.commit_from(no_excl_base, {non_ignored_db: "# helper edit\n"})
        merge_without_excl = self.make_merge(no_excl_base, head_without_excl)
        self.assertTrue(db_select(self.root, no_excl_base, head_without_excl, merge_without_excl, "Without exclude_regex")["run"])
        head_pr_excl = self.commit_from(no_excl_base, {
            select_impact.DB_RULES_PATH: json.dumps({
                **paths_no_excl,
                "cluster": {**paths_no_excl["cluster"], "exclude_regex": [f"^{non_ignored_db}$"]},
            }),
            non_ignored_db: "# helper edit\n",
        })
        merge_pr_excl = self.make_merge(no_excl_base, head_pr_excl)
        self.assertFalse(db_select(self.root, no_excl_base, head_pr_excl, merge_pr_excl, "Add exclude_regex")["run"])
        # Protected exclusive_files still trigger Databricks even if exclude_regex matches their prefix.
        head_protected = self.commit_from(no_excl_base, {
            select_impact.DB_RULES_PATH: json.dumps({
                **paths_no_excl,
                "cluster": {**paths_no_excl["cluster"], "exclude_regex": ["^jenkins/databricks/"]},
            }),
            "jenkins/databricks/test.sh": "# protected edit\n",
        })
        merge_protected = self.make_merge(no_excl_base, head_protected)
        self.assertTrue(db_select(self.root, no_excl_base, head_protected, merge_protected, "Protected edit")["run"])

    def test_shared_spark_suites_target_their_own_settings_on_every_standalone_shim(self):
        # Use the real wrappers so a missing settings override or companion fails with the suite name.
        repo = source.HERE.parents[2]
        package = "org.apache.spark.sql.rapids.suites"
        base = self.init_catalog_repo()
        rules = json.loads((repo / select_impact.RULES_PATH).read_text())
        helper_tests = json.loads((repo / select_impact.DB_RULES_PATH).read_text())["helper_tests"]
        cluster_impact = runpy.run_path(str(source.HERE / "select-impact.py"))["cluster_impact"]
        for root in rules["ut_rules"]["shared_suite_roots"]:
            directory = repo / root / package.replace(".", "/")
            wrappers = {str(p.relative_to(repo)): p.read_text() for p in directory.glob("*Suite.scala")}
            self.assertTrue(wrappers, root)
            seed = self.commit_from(base, {
                **wrappers,
                ".github/workflows/databricks-ci/test_source.py": Path(__file__).read_text(),
            })
            for path, wrapper in wrappers.items():
                with self.subTest(suite=path):
                    changed = re.sub(r"(strictGpuValidation\s*=\s*)(true|false)",
                                     lambda m: m[1] + ("false" if m[2] == "true" else "true"), wrapper)
                    self.assertNotEqual(changed, wrapper)
                    edited = self.commit_from(seed, {path: changed})
                    # cpu-ci.sh db-tests checks the literal helper paths independently of DB cluster impact.
                    self.assertEqual(self.git("--literal-pathspecs", "diff", "--name-only",
                                              seed, edited, "--", *helper_tests), path)
                    self.assertFalse(cluster_impact([os.fsencode(path)], repo=self.root, merge=edited))
                    self.assertEqual(self.plan(seed, edited), {
                        "unit": [f"{package}.{Path(path).stem}"], "integration": {},
                    })

    def test_versioned_shared_spark_suites_target_their_own_settings(self):
        # Avoid literal full suite names here because affected_suites greps the repo
        # for external refs.
        repo = source.HERE.parents[2]
        package = "org.apache.spark.sql.rapids.suites"
        base = self.init_catalog_repo()
        helper_tests = json.loads((repo / select_impact.DB_RULES_PATH).read_text())["helper_tests"]
        cluster_impact = runpy.run_path(str(source.HERE / "select-impact.py"))["cluster_impact"]
        wrappers = {
            p.relative_to(repo).as_posix(): p.read_text()
            for p in sorted((repo / "tests/src/test").glob(
                "spark*/scala*/org/apache/spark/sql/rapids/suites/*Suite.scala"))
            if "with SharedSuite" in p.read_text()
        }
        shim_dirs = {Path(path).parts[3] for path in wrappers}
        self.assertTrue({"spark340", "spark420"} <= shim_dirs, sorted(shim_dirs))
        expected_shims = {
            ("spark340", "Rapids" + "FileMetadataStructRowIndex" + "Suite"): [
                ["2.12", "340"], ["2.12", "356"], ["2.13", "350"], ["2.13", "401"], ["2.13", "420"],
            ],
            ("spark420", "Rapids" + "SimpleMetricView" + "Suite"): [
                ["2.13", "420"],
            ],
        }
        self.assertTrue(
            set(expected_shims) <= {(Path(p).parts[3], Path(p).stem) for p in wrappers},
            sorted(wrappers))
        seed = self.commit_from(base, {
            **wrappers,
            ".github/workflows/databricks-ci/test_source.py": Path(__file__).read_text(),
        })
        for path, wrapper in wrappers.items():
            with self.subTest(suite=path):
                changed = re.sub(r"(strictGpuValidation\s*=\s*)(true|false)",
                                 lambda m: m[1] + ("false" if m[2] == "true" else "true"), wrapper)
                self.assertNotEqual(changed, wrapper)
                edited = self.commit_from(seed, {path: changed})
                self.assertEqual(self.git("--literal-pathspecs", "diff", "--name-only",
                                          seed, edited, "--", *helper_tests), path)
                self.assertFalse(cluster_impact([os.fsencode(path)], repo=self.root, merge=edited))
                result = self.plan(seed, edited)
                self.assertEqual(
                    {k: v for k, v in result.items() if k != "unit_shims"},
                    {"unit": [f"{package}.{Path(path).stem}"], "integration": {}},
                )
                key = (Path(path).parts[3], Path(path).stem)
                self.assertIn(key, expected_shims, f"Missing expected unit_shims mapping for {path}")
                self.assertEqual(result["unit_shims"], expected_shims[key])

    def test_ut_shared_and_versioned_companions(self):
        base = self.init_catalog_repo()
        package = "org.apache.spark.sql.rapids.suites"

        def wrapper(name, parent, targets=()):
            selector = ""
            if targets:
                selector = (f'/*** spark-rapids-shim-json-lines\n{{"spark":{json.dumps(targets)},'
                            '"carryForward":"all"}\nspark-rapids-shim-json-lines ***/\n')
            return (f"{selector}package {package}\n"
                    f"class {name} extends {parent} with RapidsSQLTestsTrait with SharedSuite {{\n"
                    f"  override protected def suiteSettings = {name}\n"
                    '  test("sample") { assert(true) }\n'
                    "}\n"
                    f"object {name} extends SuiteTestSettings[{name}](strictGpuValidation = true) {{\n"
                    '  suite.exclude("old case")\n'
                    "}\n")

        path = "tests/src/test/{}/scala/org/apache/spark/sql/rapids/suites/{}.scala"
        shared = path.format("oss-spark", "SharedFooSuite")
        metric = path.format("spark420", "MetricFooSuite")
        alias = path.format("spark340", "AliasFooSuite")
        files = {
            shared: wrapper("SharedFooSuite", "FooSuite"),
            metric: wrapper("MetricFooSuite", "FooSuite", ["420"]),
            alias: wrapper("AliasFooSuite", "FooShim.Upstream", ["340", "350", "400", "420"]),
        }
        seed = self.commit_from(base, files)
        edit = {p: s.replace("old case", "new case") for p, s in files.items()}
        for p, shims in (
            (shared, []),
            (metric, [["2.13", "420"]]),
            (alias, [["2.12", "340"], ["2.12", "356"], ["2.13", "350"], ["2.13", "401"], ["2.13", "420"]]),
        ):
            with self.subTest(path=p):
                expected = {"unit": [f"{package}.{Path(p).stem}"], "integration": {}}
                if shims:
                    expected["unit_shims"] = shims
                for change in (edit[p], files[p].replace("assert(true)", "assert(1 == 1)")):
                    self.assertEqual(self.plan(seed, self.commit_from(seed, {p: change})), expected)

        # SharedSuite narrows suiteSettings to SuiteTestSettings[_]; matching explicit
        # return types still target the suite.
        for decl in (
            "override protected def suiteSettings: SuiteTestSettings[_] = SharedFooSuite",
            "override protected def suiteSettings: SuiteTestSettings[SharedFooSuite] = SharedFooSuite",
        ):
            with self.subTest(declaration=decl):
                typed = files[shared].replace(
                    "override protected def suiteSettings = SharedFooSuite", decl)
                expected = {"unit": [f"{package}.SharedFooSuite"], "integration": {}}
                self.assertEqual(self.plan(seed, self.commit_from(seed, {shared: typed})), expected)

        full_ut = {"unit": None, "integration": {}}
        for label, changes in (
            ("different scopes", {shared: edit[shared], metric: edit[metric]}),
            ("test POM", {shared: edit[shared], "tests/pom.xml": "<project/>"}),
            ("shared helper", {shared: edit[shared], "tests/src/test/oss-spark/scala/Helpers.scala": "object Helpers"}),
            ("wrong owner", {shared: files[shared].replace("[SharedFooSuite]", "[OtherSuite]")}),
            ("wrong settings", {shared: files[shared].replace("= SharedFooSuite", "= OtherSuite")}),
            ("wrong return type", {shared: files[shared].replace(
                "override protected def suiteSettings = SharedFooSuite",
                "override protected def suiteSettings: SuiteTestSettings[OtherSuite] = SharedFooSuite")}),
            ("backend return type", {shared: files[shared].replace(
                "override protected def suiteSettings = SharedFooSuite",
                "override protected def suiteSettings: BackendTestSettings = SharedFooSuite")}),
            ("missing mixin", {shared: files[shared].replace(" with SharedSuite", "")}),
            ("extra object", {shared: files[shared] + "object Extra\n"}),
            ("missing companion", {shared: files[shared].split("object SharedFooSuite")[0]}),
        ):
            with self.subTest(fallback=label):
                self.assertEqual(self.plan(seed, self.commit_from(seed, changes)), full_ut)
        # Versioned SharedSuite wrappers need their own SuiteTestSettings companion too:
        # dropping it (or adding a companion-less wrapper) fails safe to full UT on that shim.
        new_metric = path.format("spark420", "NewMetricFooSuite")
        versioned_full_ut = {"unit": None, "integration": {}, "unit_shims": [["2.13", "420"]]}
        for label, changes in (
            ("versioned missing companion",
             {metric: files[metric].split("object MetricFooSuite")[0]}),
            ("versioned new missing companion",
             {new_metric: wrapper("NewMetricFooSuite", "FooSuite", ["420"])
                 .split("object NewMetricFooSuite")[0]}),
        ):
            with self.subTest(fallback=label):
                self.assertEqual(self.plan(seed, self.commit_from(seed, changes)), versioned_full_ut)
        self.assertEqual(self.plan(seed, self.commit_from(seed, {
            shared: edit[shared], "sql-plugin/src/main/scala/Prod.scala": "object Prod",
        })), self.full)

    def test_ut_versioned_uniform_shim_autosparkut_and_rapids_test_settings(self):
        base = self.init_catalog_repo()

        def shim_suite(ver, cf, name, pkg="example", decl=None, body='\n  test("a") { assert(true) }\n'):
            header = decl or f"class {name} extends AnyFunSuite"
            body_part = f" {{{body}}}" if body is not None else ""
            targets = json.dumps(ver if isinstance(ver, list) else [ver])
            return (
                f'/*** spark-rapids-shim-json-lines\n{{"spark":{targets},"carryForward":"{cf}"}}\n'
                f'spark-rapids-shim-json-lines ***/\npackage {pkg}\n{header}{body_part}\n'
            )

        settings_420 = "tests/src/test/spark420/scala/org/apache/spark/sql/rapids/utils/RapidsTestSettings.scala"
        settings_411 = "tests/src/test/spark411/scala/org/apache/spark/sql/rapids/utils/RapidsTestSettings.scala"
        foo_suite = "tests/src/test/spark420/scala/org/apache/spark/sql/rapids/suites/RapidsFooSuite.scala"
        bar_suite = "tests/src/test/spark420/scala/org/apache/spark/sql/rapids/suites/RapidsBarSuite.scala"

        def make_settings(ver, entries_body, extra="", cf="sameMinor"):
            targets = json.dumps(ver if isinstance(ver, list) else [ver])
            return (
                f'/*** spark-rapids-shim-json-lines\n{{"spark":{targets},"carryForward":"{cf}"}}\n'
                f'spark-rapids-shim-json-lines ***/\n'
                "package org.apache.spark.sql.rapids.utils\n"
                "import org.apache.spark.sql.rapids.suites._\n\n"
                "class RapidsTestSettings extends BackendTestSettings {\n"
                f"{extra}"
                f"{entries_body}"
                "}\n"
            )

        seed = self.commit_from(base, {
            "tests/src/test/spark420/scala/example/S420ASuite.scala": shim_suite("420", "sameMinor", "S420ASuite"),
            "tests/src/test/spark420/scala/example/S420BSuite.scala": shim_suite("420", "sameMinor", "S420BSuite"),
            "tests/src/test/spark330/scala/example/S330OnlySuite.scala": shim_suite("330", "none", "S330OnlySuite"),
            "tests/src/test/spark411/scala/example/S411Suite.scala": shim_suite(["411", "420"], "none", "S411Suite"),
            "tests/src/test/spark411/scala/example/S411ExactSuite.scala": shim_suite("411", "none", "S411ExactSuite"),
            foo_suite: shim_suite(
                "420", "sameMinor", "RapidsFooSuite",
                pkg="org.apache.spark.sql.rapids.suites",
                decl="class RapidsFooSuite extends SparkFunSuite with RapidsSQLTestsTrait",
                body="\n  // initial body\n",
            ),
            bar_suite: shim_suite(
                "420", "sameMinor", "RapidsBarSuite",
                pkg="org.apache.spark.sql.rapids.suites",
                decl="class RapidsBarSuite extends SparkFunSuite with UnknownMixin",
                body=None,
            ),
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite]\n    .exclude("old case")\n',
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
        })

        # 1. Multiple versioned suites on the exact same shim set -> targeted list on that shim.
        m_uniform = self.commit_from(seed, {
            "tests/src/test/spark420/scala/example/S420ASuite.scala": shim_suite(
                "420", "sameMinor", "S420ASuite", body='\n  test("a") { assert(1 == 1) }\n'),
            "tests/src/test/spark420/scala/example/S420BSuite.scala": shim_suite(
                "420", "sameMinor", "S420BSuite", body='\n  test("b") { assert(2 == 2) }\n'),
        })
        self.assertEqual(self.plan(seed, m_uniform), {
            "unit": ["example.S420ASuite", "example.S420BSuite"],
            "integration": {},
            "unit_shims": [["2.13", "420"]],
        })

        # 2. Mixed shims across versioned suites -> uniform-shim guard widens unit to None (still narrowed shims).
        m_mixed = self.commit_from(seed, {
            "tests/src/test/spark420/scala/example/S420ASuite.scala": shim_suite(
                "420", "sameMinor", "S420ASuite", body='\n  test("a") { assert(1 == 1) }\n'),
            "tests/src/test/spark330/scala/example/S330OnlySuite.scala": shim_suite(
                "330", "none", "S330OnlySuite", body='\n  test("a") { assert(1 == 1) }\n'),
        })
        self.assertEqual(self.plan(seed, m_mixed), {
            "unit": None,
            "integration": {},
            "unit_shims": [["2.12", "330"], ["2.13", "420"]],
        })

        # 3. Versioned suite deletion -> widens unit to None on the affected shim.
        m_del_suite = self.commit_from(seed, {"tests/src/test/spark420/scala/example/S420ASuite.scala": None})
        self.assertEqual(self.plan(seed, m_del_suite), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "420"]],
        })

        # 4. Indirect shim_dependencies (411 -> 2.13/401): multi-target [411, 420] compiles on 420 and pulls in 401
        # where S411Suite is not compiled -> full shim UT on 401+420; exact unrepresented 411 fails safe to all shims.
        m_411 = self.commit_from(seed, {
            "tests/src/test/spark411/scala/example/S411Suite.scala": shim_suite(
                ["411", "420"], "none", "S411Suite", body='\n  test("a") { assert(2 == 2) }\n'),
        })
        self.assertEqual(self.plan(seed, m_411), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "401"], ["2.13", "420"]],
        })
        m_411_exact = self.commit_from(seed, {
            "tests/src/test/spark411/scala/example/S411ExactSuite.scala": shim_suite(
                "411", "none", "S411ExactSuite", body='\n  test("a") { assert(2 == 2) }\n'),
        })
        self.assertEqual(self.plan(seed, m_411_exact), {"unit": None, "integration": {}})

        # 5. AutoSparkUT Rapids*Suite via ut_rules.scala_suite_mixins (both braced body edit and new brace-free suite,
        # even when referenced in RapidsTestSettings).
        m_mixin_ok = self.commit_from(seed, {
            foo_suite: shim_suite(
                "420", "sameMinor", "RapidsFooSuite",
                pkg="org.apache.spark.sql.rapids.suites",
                decl="class RapidsFooSuite extends SparkFunSuite with RapidsSQLTestsTrait",
                body="\n  // body tweak\n",
            ),
        })
        self.assertEqual(self.plan(seed, m_mixin_ok), {
            "unit": ["org.apache.spark.sql.rapids.suites.RapidsFooSuite"],
            "integration": {},
            "unit_shims": [["2.13", "420"]],
        })
        added_mixin = "tests/src/test/spark420/scala/org/apache/spark/sql/rapids/suites/RapidsAddedSuite.scala"
        m_mixin_added = self.commit_from(seed, {
            added_mixin: shim_suite(
                "420", "sameMinor", "RapidsAddedSuite",
                pkg="org.apache.spark.sql.rapids.suites",
                decl="class RapidsAddedSuite extends SparkFunSuite with RapidsTestsTrait",
                body=None,
            ),
        })
        self.assertEqual(self.plan(seed, m_mixin_added), {
            "unit": ["org.apache.spark.sql.rapids.suites.RapidsAddedSuite"],
            "integration": {},
            "unit_shims": [["2.13", "420"]],
        })
        # Unconfigured mixin fails safe to full shim UT.
        m_mixin_bad = self.commit_from(seed, {
            bar_suite: shim_suite(
                "420", "sameMinor", "RapidsBarSuite",
                pkg="org.apache.spark.sql.rapids.suites",
                decl="class RapidsBarSuite extends SparkFunSuite with UnknownMixin",
                body="\n  // tweak\n",
            ),
        })
        self.assertEqual(self.plan(seed, m_mixin_bad), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "420"]],
        })

        # 6. RapidsTestSettings.scala pure enableSuite edit & addition -> targeted FQCNs on spark420.
        m_settings_edit = self.commit_from(seed, {
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite]\n    .exclude("new case")\n  enableSuite[RapidsNewSuite]\n',
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
        })
        self.assertEqual(self.plan(seed, m_settings_edit), {
            "unit": [
                "org.apache.spark.sql.rapids.suites.RapidsFooSuite",
                "org.apache.spark.sql.rapids.suites.RapidsNewSuite",
            ],
            "integration": {},
            "unit_shims": [["2.13", "420"]],
        })

        # 6b. Multiline triple-quoted string edit inside enableSuite must not be dropped when another suite also changes.
        ml_seed = self.commit_from(seed, {
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite]\n    .excludeByPrefix("""\nfirst-prefix\n""")\n'
                '  enableSuite[RapidsNewSuite]\n    .exclude("old")\n',
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
        })
        m_settings_ml = self.commit_from(ml_seed, {
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite]\n    .excludeByPrefix("""\nupdated-prefix\n""")\n'
                '  enableSuite[RapidsNewSuite]\n    .exclude("new")\n',
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
        })
        self.assertEqual(self.plan(ml_seed, m_settings_ml), {
            "unit": [
                "org.apache.spark.sql.rapids.suites.RapidsFooSuite",
                "org.apache.spark.sql.rapids.suites.RapidsNewSuite",
            ],
            "integration": {},
            "unit_shims": [["2.13", "420"]],
        })

        # 6c. Semicolon-chained enableSuite statements fail safe to full shim UT rather than dropping the second suite.
        m_settings_semi = self.commit_from(seed, {
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite].exclude("a"); enableSuite[RapidsNewSuite]\n',
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
        })
        self.assertEqual(self.plan(seed, m_settings_semi), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "420"]],
        })

        # 7. RapidsTestSettings.scala strictGpuValidation edit -> full shim UT.
        m_settings_strict = self.commit_from(seed, {
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite]\n    .exclude("old case")\n',
                extra="  override def strictGpuValidation: Boolean = false\n",
            ),
        })
        self.assertEqual(self.plan(seed, m_settings_strict), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "420"]],
        })

        # 8. RapidsTestSettings.scala deleting an enableSuite entry -> full shim UT.
        m_settings_del = self.commit_from(seed, {
            settings_420: make_settings(
                "420",
                "",
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
        })
        self.assertEqual(self.plan(seed, m_settings_del), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "420"]],
        })

        # 9. RapidsTestSettings.scala targeting [411, 420] (indirect shim_dependencies -> 401) -> full shim UT on 401+420.
        seed_411 = self.commit_from(seed, {
            settings_420: None,
            settings_411: make_settings(
                ["411", "420"],
                '  enableSuite[RapidsFooSuite]\n    .exclude("old case")\n',
                cf="none",
            ),
        })
        m_settings_411 = self.commit_from(seed_411, {
            settings_411: make_settings(
                ["411", "420"],
                '  enableSuite[RapidsFooSuite]\n    .exclude("updated")\n',
                cf="none",
            ),
        })
        self.assertEqual(self.plan(seed_411, m_settings_411), {
            "unit": None, "integration": {}, "unit_shims": [["2.13", "401"], ["2.13", "420"]],
        })

        # 10. RapidsTestSettings.scala + suite on another shim -> mixed shims widen unit to None.
        m_settings_mixed = self.commit_from(seed, {
            settings_420: make_settings(
                "420",
                '  enableSuite[RapidsFooSuite]\n    .exclude("updated")\n',
                extra="  override def strictGpuValidation: Boolean = true\n",
            ),
            "tests/src/test/spark330/scala/example/S330OnlySuite.scala": shim_suite(
                "330", "none", "S330OnlySuite", body='\n  test("a") { assert(1 == 1) }\n'),
        })
        self.assertEqual(self.plan(seed, m_settings_mixed), {
            "unit": None, "integration": {}, "unit_shims": [["2.12", "330"], ["2.13", "420"]],
        })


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
        self.lineage = {"status": "diverged", "merge_base_commit": {"sha": "0" * 40}}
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
        if path.startswith("compare/") and path.endswith(f"...refs/heads/{self.pr['base']['ref']}?per_page=1"):
            return deepcopy(self.lineage)
        views = {"actions/runs/88": self.run, "actions/runs/88/attempts/1/jobs?per_page=100":
                 {"total_count": 1, "jobs": [selector]}, f"git/ref/heads/{branch}": {"object": {"sha": self.copy}},
                 f"actions/workflows/7/runs?branch={branch}&event=push&head_sha={HEAD}&per_page=1":
                     {"workflow_runs": [{"id": self.latest}]},
                 "pulls/12": self.pr,
                 f'git/commits/{self.pr["merge_commit_sha"]}': {"sha": self.pr["merge_commit_sha"], "parents": self.parents}}
        return deepcopy(views[path])

    def cell(self):
        source.verify_cell(Path("."))

    def merge_git(self, *extra, catalog=None):
        """Return mocked git subprocess responses for verify_cell: HEAD + parents + merge catalog ls-tree/show + extras."""
        text = json.dumps({"minimum_release": self.minimum_release}).encode() if catalog is None else catalog
        return [MERGE, f"{BASE} {HEAD}", b"100644 blob ...", text, *extra]

    def test_cluster_impact_is_independent_of_cpu_helper_tests(self):
        impact = runpy.run_path(str(source.HERE / "select-impact.py"))["cluster_impact"]
        cases = [
            ([], False),
            ([".github/workflows/gpu-ci/select_impact.py", "README.md"], False),
            ([".github/workflows/gpu-ci/job_receipts.py", "README.md"], True),
            ([".github/actions/spark-archive-cache/archive.py"], False),
            ([".github/workflows/databricks-cleanup.yml"], False),
            (["jenkins/databricks/test.sh"], True),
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
            ([scala, "integration_tests/pytest.ini"], ut_target, it_full, False),
            ([".github/workflows/gpu-premerge.yml"], ut_full, it_full, True),
            ([".github/workflows/gpu-ci/impact-rules.json", ".github/workflows/databricks-ci/paths.json"], {}, {}, False),
            ([db], {}, {}, True),
            (["pom.xml", scala, python], ut_full, it_full, False),
            (None, ut_full, it_full, True),  # Neither selector can read the diff.
        ]

        def merge_json(repo, ref, path):
            self.assertEqual(ref, MERGE)
            return json.loads((repo / path).read_text())

        for paths, ut, it, needs_db in combinations:
            with self.subTest(paths=paths):
                modes = {p: "100755" if p.endswith(".sh") else "100644" for p in paths or []}
                raw = b"".join(f":{mode} {mode} aabbcc ddeeff M\0{p}\0".encode() for p, mode in modes.items())
                diff = unavailable if paths is None else raw
                def fake_git(cmd, *args, **kwargs):
                    if "rev-list" in cmd:
                        return f"{MERGE} {BASE} {HEAD}".encode()
                    if "diff" in cmd:
                        if isinstance(diff, Exception):
                            raise diff
                        return diff
                    if "cat-file" in cmd:
                        spec = cmd[-1]
                        ref, rel = spec.split(":", 1)
                        self.assertEqual(ref, MERGE)
                        target = root / rel
                        if not target.is_file():
                            raise subprocess.CalledProcessError(1, cmd)
                        raw_bytes = target.read_bytes()
                        return str(len(raw_bytes)).encode() if "-s" in cmd else raw_bytes
                    raise AssertionError(f"Unexpected git command: {cmd}")

                with patch.object(subprocess, "check_output", side_effect=fake_git):
                    db_plan = db_select(root, BASE, HEAD, MERGE, self.pr["title"])
                self.assertEqual(db_plan["run"], needs_db)

                with (
                    patch.object(subprocess, "check_output", side_effect=[unavailable if paths is None else raw]),
                    patch.object(select_impact, "merge_json", side_effect=merge_json),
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

    def test_missing_invalid_or_uncovered_merge_rules_keep_full_standalone(self):
        root = source.HERE.parents[2]
        kinds = ["unit", "integration"]
        full = gpu_matrix(root, kinds)
        db_path = "jenkins/databricks/test.sh"
        current_rules = json.loads((root / select_impact.RULES_PATH).read_text())
        for merge_rules in (FileNotFoundError("no impact policy"), {"file_owners": {}}, current_rules):
            def merge_json(repo, ref, path):
                self.assertEqual(ref, MERGE)
                if path == select_impact.DB_RULES_PATH:
                    return {"cluster": {"exclusive_files": []}}
                self.assertEqual(path, select_impact.RULES_PATH)
                if isinstance(merge_rules, Exception):
                    raise merge_rules
                return merge_rules

            with (
                self.subTest(merge_rules=merge_rules),
                patch.object(select_impact, "modified_files", return_value={db_path: "100755"}),
                patch.object(select_impact, "merge_json", side_effect=merge_json),
            ):
                self.assertEqual(gpu_matrix(root, kinds, BASE, MERGE), full)
        # Adding a new DB-exclusive file in merge paths.json takes effect immediately for standalone skipping.
        custom_db_path = "jenkins/databricks/custom_db_helper.sh"
        def merge_json_custom(repo, ref, path):
            self.assertEqual(ref, MERGE)
            if path == select_impact.DB_RULES_PATH:
                return {"cluster": {"exclusive_files": [custom_db_path]}}
            self.assertEqual(path, select_impact.RULES_PATH)
            return current_rules
        with (
            patch.object(select_impact, "modified_files", return_value={custom_db_path: "100755"}),
            patch.object(select_impact, "merge_json", side_effect=merge_json_custom),
        ):
            self.assertEqual(gpu_matrix(root, kinds, BASE, MERGE), {"include": []})

    def test_db_selection_preserves_reduced_policy_and_confirms_cell(self):
        self.pr["title"] = "[Databricks] [REDUCED-IT]"
        with (patch.dict(os.environ, EXPECTED_POLICY="0110"),
              patch.object(source.subprocess, "check_output", side_effect=self.merge_git(
                  b'{"run":true,"reduced_it":true}', b'{"17.3":"4.0.0","18.3":"4.1.0"}') * 2)):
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
        with (patch.object(source.subprocess, "check_output", side_effect=self.merge_git()),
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
            for bad_parents in (f"{OTHER} {HEAD}", f"{HEAD} {BASE}", BASE, f"{BASE} {HEAD} {OTHER}"):
                with (self.subTest(bad_parents=bad_parents),
                      patch.object(source.subprocess, "check_output", side_effect=[MERGE, bad_parents]),
                      self.assertRaisesRegex(ValueError, "parents do not match")):
                    self.cell()
            self.latest = 89
            with self.assertRaisesRegex(ValueError, "latest copy run"):
                self.cell()
            plan.assert_not_called()

    def test_bootstrap_verifies_parents_without_running_candidate_selection(self):
        candidate = Path(".")
        with (patch.object(source.subprocess, "check_output", side_effect=[MERGE, f"{BASE} {HEAD}"]) as git,
              patch.object(source, "eligible_target") as eligible,
              patch.object(source, "db_rows") as rows):
            source.verify_cell(candidate, bootstrap=True)
        self.assertEqual([c.args[0] for c in git.call_args_list], [
            ["git", "--no-replace-objects", "-C", str(candidate), "rev-parse", "HEAD"],
            ["git", "--no-replace-objects", "-C", str(candidate), "show", "-s", "--format=%P", "HEAD"],
        ])
        eligible.assert_not_called()
        rows.assert_not_called()
        with (patch.object(source.subprocess, "check_output", side_effect=[MERGE, f"{OTHER} {HEAD}"]),
              self.assertRaisesRegex(ValueError, "parents do not match")):
            source.verify_cell(candidate, bootstrap=True)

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
              patch.object(source.subprocess, "check_output", side_effect=self.merge_git()),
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
              self.assertRaisesRegex(ValueError, "6 readiness checks.*unexpected parents")):
            source.verify(self.run, "12")
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 5, 5, 5, 5])
        self.assertLessEqual(get.call_count, 23)  # Six PR/commit/compare observations and five copy rechecks.

    def test_readiness_retry_does_not_follow_changed_identity(self):
        pending = dict(self.pr, mergeable=None, merge_commit_sha=None)
        # Advancing base.sha or editing non-policy PR title text during readiness polling must succeed.
        advanced_base = dict(self.pr, title="[WIP] Reworded PR title", base=dict(self.pr["base"], sha=OTHER))
        snapshots = iter((pending, advanced_base))
        self.parents = [{"sha": OTHER}, {"sha": HEAD}]
        with (patch.dict(os.environ, EXPECTED_BASE="", EXPECTED_MERGE=""),
              patch.object(source, "api", side_effect=lambda path, *, timeout:
                           next(snapshots) if path == "pulls/12" else self.api(path))):
            _, revisions = source.verify(self.run, "12")
        self.assertEqual((revisions["base"], revisions["merge"]), (OTHER, MERGE))
        self.parents = [{"sha": BASE}, {"sha": HEAD}]

        # Transient 404 on git/commits/{merge} retries within the readiness budget.
        commit_reads = 0
        def transient_404(path, *, timeout):
            nonlocal commit_reads
            if path == f"git/commits/{MERGE}":
                commit_reads += 1
                if commit_reads == 1:
                    raise ValueError(f"GitHub GET {path} failed (HTTP 404, attempt 1/3)")
            return self.api(path)
        with (patch.dict(os.environ, EXPECTED_MERGE=""),
              patch.object(source, "api", side_effect=transient_404)):
            _, revisions = source.verify(self.run, "12")
        self.assertEqual((commit_reads, revisions["merge"]), (2, MERGE))

        for changes in ({"base": dict(self.pr["base"], ref=self.first_release_branch)},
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
        def read(path, *, timeout=45):
            if path == f"git/commits/{MERGE}":
                return {"sha": MERGE, "parents": [{"sha": BASE}, {"sha": HEAD}]}
            self.assertNotEqual(path, f"git/commits/{self.pr['merge_commit_sha']}")
            return self.api(path)
        with (patch.object(source, "api", side_effect=read), patch.object(source, "db_rows", return_value=self.db) as rows,
              patch.object(source.subprocess, "check_output", side_effect=self.merge_git())):
            self.cell()
            self.assertEqual(rows.call_args.args[1]["merge"], MERGE)
        self.posts.assert_not_called()

    def test_stale_pr_base_accepts_only_verified_target_parent(self):
        self.parents[0]["sha"] = OTHER
        for target, status, pinned_base, pinned_merge in (
            ("main", "identical", "", ""),
            ("main", "ahead", "", ""),
            (self.first_release_branch, "ahead", OTHER, MERGE),
        ):
            with (self.subTest(target=target, status=status), patch.dict(self.pr["base"], ref=target),
                  patch.dict(os.environ, EXPECTED_BASE=pinned_base, EXPECTED_MERGE=pinned_merge, EXPECTED_TARGET=target)):
                self.lineage = {"status": status, "merge_base_commit": {"sha": OTHER}}
                source.api.reset_mock()
                # Model eight seconds spent on each completed GET, including the commit lookup.
                with patch.object(source.time, "monotonic", side_effect=lambda: 8 * source.api.call_count):
                    _, revisions = source.verify(self.run, "12")
                self.assertEqual((revisions["base"], revisions["head"], revisions["merge"]), (OTHER, HEAD, MERGE))
                calls = source.api.call_args_list
                self.assertEqual([c.args[0] for c in calls],
                                 ["pulls/12", f"git/commits/{MERGE}", f"compare/{OTHER}...refs/heads/{target}?per_page=1"])
                self.assertEqual([c.kwargs["timeout"] for c in calls], [45, 37, 29])
                source.time.sleep.assert_not_called()
        self.posts.assert_not_called()

    def test_unproven_parent_or_changed_pin_cannot_replace_pr_base(self):
        cases = (
            ("diverged", OTHER, HEAD, {"status": "diverged", "merge_base_commit": {"sha": OTHER}}, ""),
            ("behind", OTHER, HEAD, {"status": "behind", "merge_base_commit": {"sha": BASE}}, ""),
            ("wrong merge base", OTHER, HEAD, {"status": "ahead", "merge_base_commit": {"sha": BASE}}, ""),
            ("wrong head", OTHER, BASE, {"status": "identical", "merge_base_commit": {"sha": OTHER}}, ""),
            ("malformed sha", "short", HEAD, {"status": "identical", "merge_base_commit": {"sha": "short"}}, ""),
            ("old pin", OTHER, HEAD, {"status": "identical", "merge_base_commit": {"sha": OTHER}}, BASE),
        )
        for label, first, second, lineage, pinned in cases:
            with self.subTest(label=label), patch.dict(os.environ, EXPECTED_BASE=pinned):
                self.parents = [{"sha": first}, {"sha": second}]
                self.lineage = lineage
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
              patch.object(source.subprocess, "check_output",
                           side_effect=self.merge_git(catalog=b'{"minimum_release":"91.01"}')) as git,
              patch.object(source, "db_rows") as rows,
              self.assertRaisesRegex(ValueError, "ineligible under the selected merge policy")):
            self.cell()
        self.assertEqual(git.call_args.args[0], ["git", "--no-replace-objects", "show", f"{MERGE}:.github/gpu-ci-suites.json"])
        rows.assert_not_called()

    def test_verify_cell_and_validate_targets_for_targeted_delta_and_build_only(self):
        versions = b'{"17.3":"4.0.0","18.3":"4.1.0"}'
        # Valid TARGETED, DELTA_LAKE_ONLY+targets, and BUILD_ONLY cells pass verify_cell.
        for mode, targets, env_targets in (
            ("TARGETED", ["cast_test.py::test_c"], '["cast_test.py::test_c"]'),
            ("DELTA_LAKE_ONLY", ["delta_lake_test.py::test_d"], '["delta_lake_test.py::test_d"]'),
            ("BUILD_ONLY", None, ""),
        ):
            plan = json.dumps({"run": True, "reduced_it": False, "modes": [mode], "targets": targets}).encode()
            with (self.subTest(mode=mode),
                  patch.dict(os.environ, DB_MODE=mode, DB_TARGETS_JSON=env_targets),
                  patch.object(source.subprocess, "check_output", side_effect=self.merge_git(plan, versions))):
                self.cell()

        # Mismatched or missing DB_TARGETS_JSON fails verify_cell.
        plan = json.dumps({"run": True, "reduced_it": False, "modes": ["TARGETED"], "targets": ["cast_test.py::test_c"]}).encode()
        for bad_env in ("", '["other_test.py::test_x"]'):
            with (self.subTest(bad_env=bad_env),
                  patch.dict(os.environ, DB_MODE="TARGETED", DB_TARGETS_JSON=bad_env),
                  patch.object(source.subprocess, "check_output", side_effect=self.merge_git(plan, versions)),
                  self.assertRaisesRegex(ValueError, "not selected")):
                self.cell()

        # validate_targets rejects invalid mode/target combinations and unsafe/duplicate syntax.
        for bad_targets, mode in (
            (None, "TARGETED"),
            (["cast_test.py"], "BUILD_ONLY"),
            (["cast_test.py"], "CI_PART1"),
            ([], "TARGETED"),
            (["cast_test.py", "cast_test.py"], "TARGETED"),
            (["../cast_test.py"], "TARGETED"),
        ):
            with self.subTest(bad_targets=bad_targets, mode=mode), self.assertRaises(ValueError):
                source.validate_targets(bad_targets, mode)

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
        with (patch.object(source.subprocess, "check_output", side_effect=self.merge_git(
                b'{"run":true,"reduced_it":false}', b'{"1.0":{}, "2.0":{}, "3.0":{}}')),
              self.assertRaisesRegex(ValueError, "6 Databricks cells; this workflow allows at most 4")):
            self.cell()
