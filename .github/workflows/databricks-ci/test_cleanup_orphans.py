# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, patch


spec = importlib.util.spec_from_file_location("sweeper", Path(__file__).with_name("cleanup-orphans.py"))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def cluster(profile="aws2", runtime="17.3", prefix="gha", **overrides):
    name = f"{prefix}-42-1-{runtime}-CI_PART2-{profile}-1"
    return dict({"cluster_id": "offline-1", "cluster_name": name, "creator_user_name": "ci",
                 "custom_tags": s.managed_tags(profile, name, s.owner_workflow(name)), "state": "RUNNING"}, **overrides)


def run(**overrides):
    repo = {"full_name": "NVIDIA/cudf-spark"}
    return dict({"id": 42, "run_attempt": 1, "workflow_id": 87, "path": s.LEGACY_WORKFLOW, "head_branch": "main",
                 "repository": repo, "head_repository": repo, "event": "workflow_run",
                 "status": "completed", "conclusion": "cancelled"}, **overrides)


class CleanupOrphansTest(unittest.TestCase):
    def setUp(self):
        self.wf = {"id": 87, "path": s.LEGACY_WORKFLOW}
        self.gh = Mock(side_effect=[self.wf, run()])
        self.sleep = patch.object(s.time, "sleep").start()
        self.addCleanup(patch.stopall)
        stderr = contextlib.redirect_stderr(io.StringIO())
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)

    def test_two_pages_dedup_terminate_wait_reverify_and_confirm_absent(self):
        info = cluster()
        db = Mock(side_effect=[{"clusters": [info, cluster(profile="aws")], "next_page_token": "next"},
                               {"clusters": [info, {}, cluster(creator_user_name="unrelated")]},
                               info, {}, cluster(state="TERMINATING"), cluster(state="TERMINATED"), {},
                               cluster(state="TERMINATED"), None])
        self.assertEqual(s.sweep(db, self.gh, "aws2", "ci"), (1, 1))
        self.assertEqual(self.gh.call_args_list, [call("actions/workflows/databricks-ci.yml"),
                                                  call("actions/runs/42/attempts/1")])
        resource = {"cluster_id": info["cluster_id"]}
        self.assertEqual(db.call_args_list[:2], [call("GET", "list", {"page_size": 100}),
                                                 call("GET", "list", {"page_size": 100, "page_token": "next"})])
        self.assertEqual([(c.args[0], c.args[1]) for c in db.call_args_list[2:]],
                         [("GET", "get"), ("POST", "delete"), ("GET", "get"), ("GET", "get"),
                          ("POST", "permanent-delete"), ("GET", "get"), ("GET", "get")])
        self.assertTrue(all(c.args[2] == resource for c in db.call_args_list[2:]))

    def test_internal_error_on_owned_terminal_attempt_is_terminated_once_before_purge(self):
        info = cluster(state="INTERNAL_ERROR")
        db = Mock(side_effect=[{"clusters": [info]}, info, {}, info, cluster(state="TERMINATED"), {}, None])
        self.assertEqual(s.sweep(db, self.gh, "aws2", "ci"), (1, 1))
        cid = {"cluster_id": info["cluster_id"]}
        self.assertEqual(db.call_args_list[1:], [
            call("GET", "get", cid), call("POST", "delete", cid), call("GET", "get", cid),
            call("GET", "get", cid), call("POST", "permanent-delete", cid), call("GET", "get", cid),
        ])

    def test_never_touch_active_or_foreign_clusters(self):
        db = Mock(return_value={"clusters": [cluster(), cluster(profile="azure3"), {},
                                             cluster(creator_user_name="someone-else")]})
        self.gh.side_effect = [self.wf, run(status="in_progress", conclusion=None)]
        self.assertEqual(s.sweep(db, self.gh, "aws2", "ci"), (1, 0))
        db.assert_called_once_with("GET", "list", {"page_size": 100})

    def test_ambiguous_get_needs_accepted_purge_and_complete_inventory(self):
        rejected = s.InvalidClusterLookup("HTTP 400 INVALID_PARAMETER_VALUE")
        info = cluster(state="TERMINATED")
        owner = s.ownership(info, "aws2", "ci")
        def remove(api):
            return s.remove(api, "aws2", "ci", info["cluster_id"], owner)

        early = Mock(side_effect=[rejected])
        with self.assertRaises(s.InvalidClusterLookup):
            remove(early)
        self.assertEqual(early.call_count, 1)
        rejected_purge = Mock(side_effect=[info, {"error_code": "UNEXPECTED"}])
        with self.assertRaisesRegex(s.SweepError, "permanent-delete"):
            remove(rejected_purge)
        self.assertEqual(rejected_purge.call_count, 2)
        db = Mock(side_effect=[info, {}, rejected, {"next_page_token": "next"},
                               {"clusters": [{"cluster_id": "other"}]}])
        self.assertTrue(remove(db))
        self.assertEqual([c.args[1] for c in db.call_args_list], ["get", "permanent-delete", "get", "list", "list"])
        self.assertEqual(db.call_args.args[2]["page_token"], "next")
        for page in ({"clusters": [cluster()]}, {"clusters": [{}]}):
            with self.subTest(page=page), self.assertRaises(s.SweepError):
                remove(Mock(side_effect=[info, {}, rejected, page]))

    def test_omitted_creator_requires_independent_workspace_get_even_for_active_attempt(self):
        listed = cluster(creator_user_name=None)
        for detail, fails in [(cluster(creator_user_name=None), True), (cluster(cluster_id="different"), True),
                              (cluster(creator_user_name="another"), False), (None, False)]:
            with self.subTest(detail=detail):
                db = Mock(side_effect=[{"clusters": [listed]}, detail])
                if fails:
                    with self.assertRaises(s.SweepError):
                        s.sweep(db, self.gh, "aws2", "ci")
                else:
                    self.assertEqual(s.sweep(db, self.gh, "aws2", "ci"), (0, 0))
                self.gh.assert_not_called()

    def test_unavailable_github_workflow_or_attempt_never_authorizes_deletion(self):
        for responses in ([{"path": "elsewhere", "id": 87}], [self.wf, s.SweepError("GitHub unavailable")]):
            db = Mock(return_value={"clusters": [cluster()]})
            with self.assertRaises(s.SweepError):
                s.sweep(db, Mock(side_effect=responses), "aws2", "ci")
            self.assertEqual(db.call_count, 1)

    def test_exact_historical_attempt_required(self):
        for change in ({"id": 43}, {"run_attempt": 2}, {"run_attempt": True}, {"workflow_id": 99},
                       {"event": "push"}, {"head_branch": "elsewhere"}, {"path": "elsewhere"},
                       {"repository": {"full_name": "other/repo"}}, {"head_repository": None},
                       {"status": "in_progress"}, {"conclusion": None}):
            with self.subTest(change=change):
                db = Mock(return_value={"clusters": [cluster()]})
                with self.assertRaises(s.SweepError):
                    s.sweep(db, Mock(side_effect=[self.wf, run(**change)]), "aws2", "ci")
                self.assertEqual(db.call_count, 1)

    def test_direct_gpu_owner_requires_exact_workflow_bot_branch_and_terminal_attempt(self):
        gpu = {"path": s.WORKFLOW, "id": 91}
        owner = run(path=s.WORKFLOW, workflow_id=91, event="push",
                    head_branch="pull-request/123", actor={"login": "copy-pr-bot[bot]"})
        for state, conclusion, done in (("in_progress", None, False), ("completed", "failure", True)):
            with self.subTest(state=state):
                info = cluster(prefix="gpu-ci", state="TERMINATED")
                db = Mock(side_effect=[{"clusters": [info]}, info, {}, None])
                api = Mock(side_effect=[gpu, dict(owner, status=state, conclusion=conclusion)])
                self.assertEqual(s.sweep(db, api, "aws2", "ci"), (1, int(done)))
                self.assertEqual(api.call_args_list, [call("actions/workflows/gpu-premerge.yml"),
                                                      call("actions/runs/42/attempts/1")])
                self.assertEqual(any(c.args[0] == "POST" for c in db.call_args_list), done)
        for change in ({"actor": {"login": "contributor"}}, {"head_branch": "main"},
                       {"head_branch": "pull-request/1/nested"}, {"event": "workflow_dispatch"},
                       {"workflow_id": 87}, {"run_attempt": 2}, {"path": s.LEGACY_WORKFLOW},
                       {"path": ".github/workflows/gpu-ci.yml"}):
            with self.subTest(change=change), self.assertRaises(s.SweepError):
                s.terminal_attempt(Mock(return_value=dict(owner, **change)), gpu, 42, 1)

    def test_mixed_native_and_legacy_tags_never_authorize_removal(self):
        for prefix, wrong_workflow in (("gha", s.WORKFLOW), ("gpu-ci", s.LEGACY_WORKFLOW)):
            with self.subTest(prefix=prefix):
                info = cluster(prefix=prefix)
                info["custom_tags"] = s.managed_tags("aws2", info["cluster_name"], wrong_workflow)
                db = Mock(return_value={"clusters": [info]})
                with self.assertRaises(s.SweepError):
                    s.sweep(db, self.gh, "aws2", "ci")
                self.gh.assert_not_called()
                self.assertEqual(db.call_count, 1)

    def test_incomplete_inventory_is_not_a_successful_sweep(self):
        for pages in ([{"clusters": [cluster()], "next_page_token": "x"}, {"next_page_token": "x"}],
                      [{"clusters": {}}], [{"clusters": [cluster(cluster_name="wrong-name")]}],
                      [{"clusters": [cluster(custom_tags={})]}],
                      [{"clusters": [cluster(custom_tags={"CI_MANAGED_BY": s.MANAGER})]}],
                      [{"clusters": [cluster(cluster_id="")]}],
                      [{"next_page_token": "x"}, s.SweepError("list unavailable")]):
            with self.subTest(pages=pages):
                db = Mock(side_effect=pages)
                with self.assertRaises(s.SweepError):
                    s.sweep(db, self.gh, "aws2", "ci")
                self.gh.assert_not_called()
                self.assertTrue(all(c.args[:2] == ("GET", "list") for c in db.call_args_list))

    def test_revalidate_creator_tags_name_and_id_before_each_mutation(self):
        for changed in (cluster(creator_user_name="another"), cluster(creator_user_name=None),
                        cluster(cluster_name="replacement"), cluster(custom_tags={}), cluster(cluster_id="replacement")):
            for after_terminate in (False, True):
                with self.subTest(changed=changed, after_terminate=after_terminate):
                    # A missing creator in the list is never an authorization to delete.
                    listed = cluster()
                    del listed["creator_user_name"]
                    db = Mock(side_effect=[{"clusters": [listed]}, cluster()] + ([cluster(), {}] if after_terminate else [])
                              + [dict(changed, state="TERMINATED")])
                    with self.assertRaises(s.SweepError):
                        s.sweep(db, Mock(side_effect=[self.wf, run()]), "aws2", "ci")
                    self.assertEqual([c.args[1] for c in db.call_args_list if c.args[0] == "POST"],
                                     ["delete"] if after_terminate else [])

    def test_retired_runtime_still_requires_exact_owner_and_terminal_run(self):
        info = cluster(runtime="14.3", state="TERMINATED")
        db = Mock(side_effect=[{"clusters": [info]}, info, {}, None])
        self.assertEqual(s.sweep(db, self.gh, "aws2", "ci"), (1, 1))
        for label in ("14.03", "14.3.x", "latest", "14.3/other"):
            with self.subTest(label=label), self.assertRaises(s.SweepError):
                s.ownership(cluster(runtime=label), "aws2", "ci")

    def test_404_idempotent_but_timeout_and_ambiguous_post_not_success(self):
        for remaining in ([None], [cluster(), None], [cluster(state="TERMINATED"), None]):
            db = Mock(side_effect=[{"clusters": [cluster()]}] + remaining)
            self.assertEqual(s.sweep(db, Mock(side_effect=[self.wf, run()]), "aws2", "ci"), (1, 0))
        for detail in (cluster(), cluster(state="TERMINATED")):
            db = Mock(side_effect=[{"clusters": [cluster()]}, detail, s.SweepError("POST timed out")])
            with self.assertRaises(s.SweepError):
                s.sweep(db, Mock(side_effect=[self.wf, run()]), "aws2", "ci")
            self.assertEqual(db.call_count, 3)
        with patch.object(s.time, "monotonic", side_effect=[0, 0, 1, 1, 181]):
            db = Mock(side_effect=[{"clusters": [cluster()]}, cluster(state="TERMINATING")])
            with self.assertRaises(s.SweepError):
                s.sweep(db, self.gh, "aws2", "ci")
            self.assertTrue(all(c.args[0] == "GET" for c in db.call_args_list))

    def test_transport_scopes_404_to_databricks_ids_and_refuses_redirects(self):
        requests = Mock(RequestException=RuntimeError)
        with patch.dict(sys.modules, requests=requests):
            api = s.transport("https://test.invalid/", "fixture")
            requests.request.return_value = Mock(status_code=400, json=lambda: {"error_code": "INVALID_PARAMETER_VALUE"})
            with self.assertRaises(s.InvalidClusterLookup):
                api("GET", "get", {"cluster_id": "offline-1"})
            for status, body, endpoint, missing in [(404, {"error_code": "RESOURCE_DOES_NOT_EXIST"}, "get", True),
                    (404, {}, "get", False), (404, {"error_code": "ENDPOINT_NOT_FOUND"}, "delete", False),
                    (404, {}, "permanent-delete", False),
                    (400, {"error_code": "RESOURCE_DOES_NOT_EXIST"}, "permanent-delete", True),
                    (400, {"error_code": "other"}, "delete", False), (403, {}, "delete", False),
                    (404, {}, "actions/runs/42/attempts/1", False), (404, {}, "list", False),
                    (206, {"clusters": []}, "list", False), (202, {}, "permanent-delete", False),
                    (302, {}, "get", False), (503, {}, "get", False)]:
                with self.subTest(status=status, endpoint=endpoint):
                    requests.request.return_value = Mock(status_code=status, content=b"{}", json=lambda: body)
                    method = "POST" if endpoint in ("delete", "permanent-delete") else "GET"
                    if missing:
                        self.assertIsNone(api(method, endpoint))
                    else:
                        with self.assertRaises(s.SweepError):
                            api(method, endpoint)
                    self.assertFalse(requests.request.call_args.kwargs["allow_redirects"])

    def test_configured_principal_required_before_network(self):
        env = {"DATABRICKS_TOKEN": "fixture", "GH_TOKEN": "fixture",
               "DATABRICKS_PROFILES_JSON": json.dumps({"aws2": {"host": "https://sample.cloud.databricks.com/"}})}
        with (patch.object(sys, "argv", ["cleanup-orphans.py", "--profile", "aws2"]),
              patch.object(s, "transport", return_value=Mock(return_value={})) as transport):
            with patch.dict(s.os.environ, env, clear=True), self.assertRaisesRegex(ValueError, "principal"):
                s.main()
            transport.assert_not_called()

    def test_verify_authenticated_principal_before_accepting_empty_inventory(self):
        host = "https://sample.cloud.databricks.com"
        me = host + "/api/2.0/preview/scim/v2/Me"
        inventory = host + "/api/2.1/clusters/list"
        env = {"DATABRICKS_TOKEN": "profile-fixture", "GH_TOKEN": "github-fixture",
               "DATABRICKS_PROFILES_JSON": json.dumps({"aws2": {"host": host + "/", "creator_user_name": "ci"}})}
        for status, body, error in [(200, {"userName": "ci"}, None),
                                    (200, {"userName": "other"}, "principal"),
                                    (200, {}, "principal"),
                                    (403, {}, "HTTP 403"),
                                    (206, {"userName": "ci"}, "HTTP 206")]:
            def request(method, url, **kwargs):
                self.assertEqual(method, "GET")
                self.assertFalse(kwargs["allow_redirects"])
                self.assertEqual(kwargs["headers"]["Authorization"], "Bearer profile-fixture")
                if url == me:
                    self.assertEqual(kwargs["params"], {"attributes": "userName"})
                    return Mock(status_code=status, json=lambda: body)
                self.assertEqual(url, inventory)
                return Mock(status_code=200, json=lambda: {"clusters": []})

            requests = Mock(RequestException=RuntimeError)
            requests.request.side_effect = request
            with (self.subTest(status=status, body=body), patch.dict(sys.modules, requests=requests),
                  patch.dict(s.os.environ, env, clear=True),
                  patch.object(sys, "argv", ["cleanup-orphans.py", "--profile", "aws2"])):
                if error:
                    with self.assertRaisesRegex(s.SweepError, error):
                        s.main()
                else:
                    s.main()
                self.assertEqual([c.args[1] for c in requests.request.call_args_list],
                                 [me] if error else [me, inventory])

    def test_invalid_workspace_rejected_before_sending_credentials(self):
        env = {"DATABRICKS_PROFILES_JSON": json.dumps({"aws2": {
            "host": "https://not-a-workspace.invalid", "creator_user_name": "ci"}})}
        with (patch.dict(s.os.environ, env, clear=True), patch.object(sys, "argv", ["cleanup", "--profile", "aws2"]),
              patch.object(s, "transport") as transport, self.assertRaisesRegex(ValueError, "workspace URL")):
            s.main()
        transport.assert_not_called()

    def test_delta_lake_only_ownership_matching_and_sweep(self):
        gpu = {"path": s.WORKFLOW, "id": 91}
        owner = run(path=s.WORKFLOW, workflow_id=91, event="push",
                    head_branch="pull-request/123", actor={"login": "copy-pr-bot[bot]"})
        for runtime, profile, slot in (("17.3", "aws2", 1), ("18.3", "azure3", 2)):
            name = f"gpu-ci-42-1-{runtime}-DELTA_LAKE_ONLY-{profile}-{slot}"
            info = cluster(profile=profile, runtime=runtime, prefix="gpu-ci", cluster_name=name,
                           custom_tags=s.managed_tags(profile, name, s.WORKFLOW))
            with self.subTest(name=name):
                self.assertEqual(s.ownership(info, profile, "ci"), (name, 42, 1))
                # Active attempt is never terminated.
                db_active = Mock(return_value={"clusters": [info]})
                api_active = Mock(side_effect=[gpu, dict(owner, status="in_progress", conclusion=None)])
                self.assertEqual(s.sweep(db_active, api_active, profile, "ci"), (1, 0))
                db_active.assert_called_once_with("GET", "list", {"page_size": 100})
                # Terminal attempt is terminated and permanently deleted.
                terminated = dict(info, state="TERMINATED")
                db_term = Mock(side_effect=[{"clusters": [info]}, info, {}, terminated, {}, None])
                api_term = Mock(side_effect=[gpu, dict(owner, status="completed", conclusion="failure")])
                self.assertEqual(s.sweep(db_term, api_term, profile, "ci"), (1, 1))
                self.assertEqual([(c.args[0], c.args[1]) for c in db_term.call_args_list[1:]],
                                 [("GET", "get"), ("POST", "delete"), ("GET", "get"),
                                  ("POST", "permanent-delete"), ("GET", "get")])
        # Missing management tag on a DELTA_LAKE_ONLY-named cluster fails loudly.
        untagged_name = "gpu-ci-42-1-17.3-DELTA_LAKE_ONLY-aws2-1"
        untagged = cluster(cluster_name=untagged_name, custom_tags={})
        with self.assertRaisesRegex(s.SweepError, "missing its management tag"):
            s.ownership(untagged, "aws2", "ci")
        # Future uppercase snake-case mode names are accepted without editing cleanup-orphans.py.
        for future_mode in ("CI_PART3", "ICEBERG_ONLY", "UC_ONLY"):
            future_name = f"gpu-ci-42-1-17.3-{future_mode}-aws2-1"
            future = cluster(cluster_name=future_name, custom_tags=s.managed_tags("aws2", future_name, s.WORKFLOW))
            with self.subTest(future_mode=future_mode):
                self.assertEqual(s.ownership(future, "aws2", "ci"), (future_name, 42, 1))
        # Malformed mode syntax (lowercase, hyphenated, empty, leading digit, single-char) is rejected.
        for bad_mode in ("delta_lake_only", "DELTA-ONLY", "", "1MODE", "X"):
            bad_name = f"gpu-ci-42-1-17.3-{bad_mode}-aws2-1"
            bad = cluster(cluster_name=bad_name, custom_tags=s.managed_tags("aws2", bad_name, s.WORKFLOW))
            with self.subTest(bad_mode=bad_mode), self.assertRaisesRegex(s.SweepError, "managed-cluster identity"):
                s.ownership(bad, "aws2", "ci")

    def test_bad_cluster_during_listing_does_not_block_sweeping_other_orphans(self):
        gpu = {"path": s.WORKFLOW, "id": 91}
        owner = run(path=s.WORKFLOW, workflow_id=91, event="push",
                    head_branch="pull-request/123", actor={"login": "copy-pr-bot[bot]"})
        bad_name = "gpu-ci-42-1-17.3-delta-only-aws2-1"
        bad = cluster(cluster_id="bad-1", cluster_name=bad_name,
                      custom_tags=s.managed_tags("aws2", bad_name, s.WORKFLOW))
        orphan_name = "gpu-ci-42-1-17.3-DELTA_LAKE_ONLY-aws2-1"
        orphan = cluster(cluster_id="orphan-1", cluster_name=orphan_name,
                         custom_tags=s.managed_tags("aws2", orphan_name, s.WORKFLOW), state="RUNNING")
        terminated = dict(orphan, state="TERMINATED")
        db = Mock(side_effect=[{"clusters": [bad, orphan]}, orphan, {}, terminated, {}, None])
        api = Mock(side_effect=[gpu, dict(owner, status="completed", conclusion="failure")])
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), self.assertRaisesRegex(s.SweepError, "1 managed cluster"):
            s.sweep(db, api, "aws2", "ci")
        # Verified orphan was terminated and permanently deleted; bad cluster was never mutated.
        self.assertEqual([(c.args[0], c.args[1], c.args[2]) for c in db.call_args_list[1:]], [
            ("GET", "get", {"cluster_id": "orphan-1"}),
            ("POST", "delete", {"cluster_id": "orphan-1"}),
            ("GET", "get", {"cluster_id": "orphan-1"}),
            ("POST", "permanent-delete", {"cluster_id": "orphan-1"}),
            ("GET", "get", {"cluster_id": "orphan-1"}),
        ])
        self.assertIn("::warning::aws2: cluster bad-1:", buf.getvalue())

        # Conflicting duplicate cluster_id across pages is skipped without blocking another valid orphan.
        dup_a = cluster(cluster_id="dup-1", prefix="gpu-ci")
        dup_b_name = "gpu-ci-99-1-17.3-CI_PART1-aws2-1"
        dup_b = cluster(cluster_id="dup-1", cluster_name=dup_b_name,
                        custom_tags=s.managed_tags("aws2", dup_b_name, s.WORKFLOW))
        db_dup = Mock(side_effect=[
            {"clusters": [dup_a], "next_page_token": "p2"},
            {"clusters": [dup_b, orphan]},
            orphan, {}, terminated, {}, None,
        ])
        api_dup = Mock(side_effect=[gpu, dict(owner, status="completed", conclusion="failure")])
        buf_dup = io.StringIO()
        with contextlib.redirect_stderr(buf_dup), self.assertRaisesRegex(s.SweepError, "1 managed cluster"):
            s.sweep(db_dup, api_dup, "aws2", "ci")
        self.assertTrue(all(c.args[2] == {"cluster_id": "orphan-1"} for c in db_dup.call_args_list[2:]))
        self.assertIn("::warning::aws2: cluster dup-1:", buf_dup.getvalue())

    def test_targeted_and_build_only_ownership_matching_and_sweep(self):
        gpu = {"path": s.WORKFLOW, "id": 91}
        owner = run(path=s.WORKFLOW, workflow_id=91, event="push",
                    head_branch="pull-request/123", actor={"login": "copy-pr-bot[bot]"})
        for mode, runtime, profile, slot in (("TARGETED", "17.3", "aws2", 1), ("BUILD_ONLY", "18.3", "azure3", 2)):
            name = f"gpu-ci-42-1-{runtime}-{mode}-{profile}-{slot}"
            info = cluster(profile=profile, runtime=runtime, prefix="gpu-ci", cluster_name=name,
                           custom_tags=s.managed_tags(profile, name, s.WORKFLOW))
            with self.subTest(name=name):
                self.assertEqual(s.ownership(info, profile, "ci"), (name, 42, 1))
                db_active = Mock(return_value={"clusters": [info]})
                api_active = Mock(side_effect=[gpu, dict(owner, status="in_progress", conclusion=None)])
                self.assertEqual(s.sweep(db_active, api_active, profile, "ci"), (1, 0))
                terminated = dict(info, state="TERMINATED")
                db_term = Mock(side_effect=[{"clusters": [info]}, info, {}, terminated, {}, None])
                api_term = Mock(side_effect=[gpu, dict(owner, status="completed", conclusion="failure")])
                self.assertEqual(s.sweep(db_term, api_term, profile, "ci"), (1, 1))
                self.assertEqual([(c.args[0], c.args[1]) for c in db_term.call_args_list[1:]],
                                 [("GET", "get"), ("POST", "delete"), ("GET", "get"),
                                  ("POST", "permanent-delete"), ("GET", "get")])
                untagged = cluster(cluster_name=name, custom_tags={})
                with self.assertRaisesRegex(s.SweepError, "missing its management tag"):
                    s.ownership(untagged, profile, "ci")
