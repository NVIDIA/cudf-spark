# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the GHA orchestration boundary without a cluster, credentials or network."""

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch


SCRIPT = Path(__file__).resolve().parents[3] / ".github/workflows/databricks-ci/attempts.py"
COPY_REF = "refs/heads/pull-request/52"
spec = importlib.util.spec_from_file_location("gha_db_attempts", SCRIPT)
attempts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attempts)


class Workspace:
    """Independent API-side records: the controller cannot change these via its local state."""

    def __init__(self):
        self.calls = []
        self.records = {}
        self.specs = []
        self.startups = []
        self.creator = "fixture-principal"

    def api(self, method, path, **data):
        op = path.rsplit("/", 1)[1]
        self.calls.append((method, op))
        if op == "Me":
            return {"userName": self.creator}
        if op == "create":
            self.specs.append(data)
            cid = f"fixture-{len(self.specs)}"
            self.records[cid] = {**data, "cluster_id": cid, "creator_user_name": self.creator,
                                 **(self.startups.pop(0) if self.startups else {"state": "RUNNING"})}
            return {"cluster_id": cid}
        cid = data["cluster_id"]
        if op == "get":
            if cid not in self.records:
                raise attempts.https.MissingCluster("GET: fixture no longer exists")
            return self.records[cid].copy()
        if op == "delete":
            self.records[cid]["state"] = "TERMINATED"
        elif op == "permanent-delete":
            if self.records[cid]["state"] != "TERMINATED":
                raise AssertionError("permanent-delete on a nonterminal cluster")
            del self.records[cid]
        else:
            raise AssertionError(op)
        return {}

    def writes(self):
        return [op for method, op in self.calls if method == "POST"]


class GhaAttemptsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.step_output = self.root / "step-output"
        self.step_output.touch()
        self.args = argparse.Namespace(operation="run", runtime="17.3", mode="CI_PART2", reduced=False,
                                      state_dir=self.root / "row", candidate=self.root / "candidate",
                                      merge_sha="a" * 40)
        self.adapter = Mock()
        self.approval = self.enter(patch.object(attempts, "active_run"))
        self.discover = self.enter(patch.object(attempts, "discover", return_value={"17.3": "4.0.0"}))
        self.api = Workspace()
        self.adapter.creator_name.return_value = self.api.creator
        self.env = dict(DATABRICKS_HOST="synthetic", DATABRICKS_TOKEN="offline", DATABRICKS_CLOUD="aws",
                        DATABRICKS_DRIVER="driver", DATABRICKS_WORKER="worker", DATABRICKS_RUNTIME="runtime")
        self.adapter.attempt_env.side_effect = lambda *args: {**self.env}
        self.adapter.cleanup_env.return_value = {**self.env}
        self.adapter.run_workload.return_value = 0
        self.adapter.source_manifest.return_value = {"sha": self.args.merge_sha, "pins": {}}
        self.enter(patch.dict(attempts.os.environ, {"GITHUB_RUN_ID": "42", "GITHUB_RUN_ATTEMPT": "1",
                       "GITHUB_REPOSITORY": attempts.REPO, "RUNNER_TEMP": str(self.root),
                       "GITHUB_OUTPUT": str(self.step_output),
                       "GITHUB_REF": COPY_REF, "GITHUB_REF_PROTECTED": "true", "GITHUB_EVENT_NAME": "push",
                       "GITHUB_SHA": "b" * 40,
                       "GITHUB_ACTOR": "copy-pr-bot[bot]",
                       "GITHUB_WORKFLOW_REF": f"{attempts.REPO}/.github/workflows/gpu-premerge.yml@{COPY_REF}"}, clear=True))
        self.enter(patch.dict(sys.modules, {"requests": Mock()}))  # Legacy template imports requests.
        self.client = self.enter(patch.object(attempts.https, "workspace_api", return_value=self.api.api))
        self.enter(patch.object(attempts.https.time, "sleep"))
        self.enter(contextlib.redirect_stdout(io.StringIO()))

    def enter(self, context):
        result = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return result

    def run_row(self):
        attempts.run_row(self.args, self.adapter)

    def post(self):
        self.args.operation = "cleanup"
        self.run_row()

    def test_manual_ssh_default_and_optional_config_unchanged(self):
        module = importlib.util.spec_from_file_location("clusterutils", attempts.DB / "clusterutils.py")
        utils = importlib.util.module_from_spec(module)
        with patch.dict(sys.modules, {"requests": Mock()}):
            module.loader.exec_module(utils)
        opts = utils.ClusterUtils.get_ssh_options
        self.assertEqual(opts("key")[-2:], ["-p", "2200"])
        cfg = str(self.root / "ssh_config")
        with patch.dict(attempts.os.environ, DATABRICKS_SSH_CONFIG=cfg):
            self.assertIn("StrictHostKeyChecking=no", opts("key"))
            self.assertEqual(opts("key")[-2:], ["-F", cfg])

    def test_success_then_post_cleanup(self):
        self.run_row()
        self.assertEqual(self.api.writes(), ["create"])
        self.assertEqual(self.api.calls[-1], ("GET", "get"))
        self.adapter.source_manifest.assert_called_once_with(self.args.candidate.resolve(), self.args.merge_sha)
        build, test = self.adapter.run_workload.call_args_list
        self.assertEqual([build.args[0], test.args[0]], ["build", "test"])
        for call in (build, test):
            self.assertEqual(call.args[1]["DATABRICKS_CLUSTER_ID"], "fixture-1")
            self.assertNotIn("DATABRICKS_DRIVER_ADDRESS", call.args[1])
            self.assertIs(call.args[-1], self.adapter.source_manifest.return_value)
        config, = self.api.specs
        name = "gpu-ci-42-1-17.3-CI_PART2-aws2-1"
        self.assertEqual(config["cluster_name"], name)
        self.assertEqual(config["custom_tags"], {
            "CI_MANAGED_BY": "cudf-spark-gpu-ci", "CI_REPOSITORY": "NVIDIA/cudf-spark",
            "CI_WORKFLOW": ".github/workflows/gpu-premerge.yml", "CI_PROFILE": "aws2", "CI_BUILD_TAG": name,
            "ResourceClass": "SingleNode",
        })
        self.assertNotIn("ssh_public_keys", config)
        self.assertEqual(config["autotermination_minutes"], 390)
        self.assertEqual((config["data_security_mode"], config["single_user_name"]), ("SINGLE_USER", self.api.creator))
        self.assertEqual((config["driver_node_type_id"], config["node_type_id"]), ("driver", "worker"))
        self.assertEqual(config["aws_attributes"]["availability"], "SPOT_WITH_FALLBACK")
        self.assertFalse((self.args.state_dir / "work").exists())
        self.post()
        self.post()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])
        self.assertTrue((self.args.state_dir / "cleanup-complete").is_file())

    def test_validate_inputs_and_identity_before_create(self):
        self.args.runtime = "19.10"
        with self.assertRaisesRegex(attempts.Failure, "not enabled"):
            self.run_row()
        self.adapter.source_manifest.assert_not_called()
        self.args.runtime = "17.3"
        self.adapter.creator_name.return_value = "wrong-principal"
        with self.assertRaisesRegex(attempts.Failure, "principal"):
            self.run_row()
        self.assertEqual(self.api.calls, [("GET", "Me")])
        self.assertEqual(self.api.writes(), [])
        self.assertEqual(self.step_output.read_text(), "no_create_requested=true\n")

    def test_superseded_after_workspace_preflight_cannot_allocate(self):
        def supersede(*_):
            self.assertEqual(self.api.calls, [("GET", "Me")])
            raise ValueError("latest copy run ID changed")

        self.approval.side_effect = supersede
        with self.assertRaisesRegex(attempts.Failure, "allocation not authorized: latest copy"):
            self.run_row()
        self.approval.assert_called_once_with("52", "b" * 40, "42", "1")
        self.assertFalse(self.api.writes())
        self.assertFalse(list(self.args.state_dir.rglob("*.started")))
        self.assertFalse(list(self.args.state_dir.rglob("state.json")))
        self.adapter.run_workload.assert_not_called()
        self.assertEqual(self.step_output.read_text(), "no_create_requested=true\n")
        self.post()
        self.approval.assert_called_once()

    def test_cleanup_step_outputs_only_verified_allocated_removal(self):
        output = self.root / "outputs"

        def cleanup_output():
            output.write_text("")
            argv = ["attempts.py", "cleanup", "--runtime", self.args.runtime, "--mode", self.args.mode,
                    "--state-dir", str(self.args.state_dir)]
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, workload=self.adapter), \
                    patch.object(attempts.signal, "signal"), patch.dict(attempts.os.environ, GITHUB_OUTPUT=str(output)):
                attempts.main()
            return output.read_text()

        self.adapter.creator_name.return_value = "wrong-principal"
        with self.assertRaisesRegex(attempts.Failure, "principal"):
            self.run_row()
        self.assertEqual(cleanup_output(), "")
        self.assertEqual(self.api.writes(), [])
        self.step_output.write_text("")  # A new step has its own GITHUB_OUTPUT file.

        self.args.state_dir = self.root / "failed-cell"
        self.adapter.creator_name.return_value = self.api.creator
        self.adapter.run_workload.return_value = 12
        with self.assertRaisesRegex(attempts.Failure, "Build failed"):
            self.run_row()
        self.assertEqual(self.step_output.read_text(), "")
        for _ in range(2):
            self.assertEqual(cleanup_output(), "allocated_cleaned=true\n")
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_four_cells_create_at_most_four_clusters_even_after_confirmed_stockouts(self):
        self.discover.return_value["18.3"] = "4.1.0"
        self.api.startups = [{"state": "TERMINATED", "termination_reason": {
            "code": "CLOUD_PROVIDER_RESOURCE_STOCKOUT", "type": "CLIENT_ERROR"}}] * 4
        for runtime in self.discover.return_value:
            for mode in ("CI_PART1", "CI_PART2"):
                with self.subTest(runtime=runtime, mode=mode):
                    self.args.runtime, self.args.mode = runtime, mode
                    self.args.state_dir = self.root / f"{runtime}-{mode}"
                    self.args.operation = "run"
                    with self.assertRaisesRegex(attempts.Failure, "STOCKOUT"):
                        self.run_row()
                    self.post()
                    self.assertTrue((self.args.state_dir / "cleanup-complete").is_file())
        self.assertEqual(self.api.writes(), ["create", "permanent-delete"] * 4)
        self.adapter.run_workload.assert_not_called()

    def test_transient_preflight_can_use_another_profile_before_the_single_create(self):
        unavailable = Mock(side_effect=attempts.https.TransientRequest("GET /Me: HTTP 503"))
        self.client.side_effect = [unavailable, self.api.api, self.api.api]
        self.run_row()
        self.assertEqual(self.step_output.read_text(), "")
        self.post()
        unavailable.assert_called_once_with("GET", "/api/2.0/preview/scim/v2/Me", attributes="userName")
        self.assertEqual(self.api.specs[0]["custom_tags"]["CI_PROFILE"], "aws")
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_unavailable_preflights_fail_without_any_create(self):
        api = Mock(side_effect=attempts.https.TransientRequest("GET /Me: HTTP 503"))
        self.client.return_value = api
        with self.assertRaisesRegex(attempts.Failure, "azure3.*503"):
            self.run_row()
        self.assertEqual(self.client.call_count, len(attempts.PROVIDERS))
        identity_get = call("GET", "/api/2.0/preview/scim/v2/Me", attributes="userName")
        self.assertEqual(api.call_args_list, [identity_get] * len(attempts.PROVIDERS))
        self.assertEqual(self.step_output.read_text(), "no_create_requested=true\n")

    def test_auth_error_before_allocation_proves_no_create(self):
        transient = attempts.https.TransientRequest("GET /Me: HTTP 503")
        api = Mock(side_effect=[transient, transient, RuntimeError("GET /Me: HTTP 403")])
        self.client.return_value = api
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.run_row()
        identity_get = call("GET", "/api/2.0/preview/scim/v2/Me", attributes="userName")
        self.assertEqual(api.call_args_list, [identity_get] * 3)
        self.assertEqual(self.step_output.read_text(), "no_create_requested=true\n")

    def test_passing_cell_cannot_reuse_its_cleaned_slot_or_another_retry_admission(self):
        self.run_row()
        self.post()
        self.args.operation = "run"
        self.args.state_dir = self.root / "fresh-runner"
        self.client.reset_mock()
        for stale in ("", "43:2:17.3:CI_PART2", "42:1:17.3:CI_PART2",
                      "42:2:18.3:CI_PART2", "42:2:17.3:CI_PART1"):
            with self.subTest(stale=stale), patch.dict(attempts.os.environ, GITHUB_RUN_ATTEMPT="2",
                                                       DB_RETRY_SLOT=stale), self.assertRaisesRegex(
                    attempts.Failure, "rerun"):
                self.run_row()
        self.client.assert_not_called()
        self.assertFalse(self.args.state_dir.exists())
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_failed_build_and_test_cells_can_run_once_each_in_an_admitted_retry(self):
        self.discover.return_value["18.3"] = "4.1.0"
        failures = {("17.3", "CI_PART1"): "build", ("18.3", "CI_PART2"): "test"}
        for attempt in ("1", "2"):
            for runtime in self.discover.return_value:
                for mode in ("CI_PART1", "CI_PART2"):
                    failed_phase = failures.get((runtime, mode))
                    # The protected prior-attempt verifier grants only the failed cells a retry.
                    slot = f"42:2:{runtime}:{mode}" if attempt == "2" and failed_phase else ""
                    with self.subTest(attempt=attempt, runtime=runtime, mode=mode), patch.dict(
                            attempts.os.environ, GITHUB_RUN_ATTEMPT=attempt, DB_RETRY_SLOT=slot,
                            GITHUB_TRIGGERING_ACTOR="copy-pr-bot[bot]" if attempt == "1" else "maintainer"):
                        self.args.operation = "run"
                        self.args.runtime, self.args.mode = runtime, mode
                        self.args.state_dir = self.root / f"{attempt}-{runtime}-{mode}"
                        if attempt == "2" and not slot:
                            with self.assertRaisesRegex(attempts.Failure, "rerun"):
                                self.run_row()
                            continue
                        if attempt == "1" and failed_phase:
                            self.adapter.run_workload.side_effect = [12] if failed_phase == "build" else [0, 12]
                            with self.assertRaisesRegex(attempts.Failure, f"{failed_phase.capitalize()} failed"):
                                self.run_row()
                        else:
                            self.adapter.run_workload.side_effect = None
                            self.run_row()
                        self.post()
        retry_names = [s["cluster_name"] for s in self.api.specs[4:]]
        self.assertEqual(retry_names, ["gpu-ci-42-2-17.3-CI_PART1-aws2-1", "gpu-ci-42-2-18.3-CI_PART2-aws2-1"])
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"] * 6)

    def test_unexpected_compute_is_cleaned_without_running_approved_source(self):
        self.api.startups = [{"state": "RUNNING", "data_security_mode": "NONE"}]
        with self.assertRaisesRegex(attempts.Failure, "dedicated single-node"):
            self.run_row()
        self.adapter.run_workload.assert_not_called()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_lost_workload_response_does_not_reexecute(self):
        self.adapter.run_workload.side_effect = [0, attempts.https.TransientRequest("GET command status timed out")]
        with self.assertRaisesRegex(attempts.https.TransientRequest, "command status timed out"):
            self.run_row()
        self.assertEqual(len(self.adapter.run_workload.call_args_list), 2)
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])
        self.assertEqual(self.step_output.read_text(), "")

    def test_lost_create_response_no_second_allocation(self):
        def ambiguous(method, path, **data):
            result = self.api.api(method, path, **data)
            if path.endswith("/create"):
                raise attempts.https.TransientRequest("POST create timed out")
            return result
        self.client.return_value = ambiguous
        with self.assertRaisesRegex(attempts.Failure, "create timed out.*No confirmed cluster ID"):
            self.run_row()
        self.assertEqual(self.step_output.read_text(), "")
        with self.assertRaisesRegex(attempts.Failure, "No confirmed cluster ID"):
            self.post()
        self.args.operation = "run"
        self.args.state_dir = self.root / "fresh-runner"
        with patch.dict(attempts.os.environ, GITHUB_RUN_ATTEMPT="2"), self.assertRaisesRegex(
                attempts.Failure, "rerun"):
            self.run_row()
        self.assertEqual(self.api.writes(), ["create"])

    def test_foreign_cluster_record_blocks_cleanup_and_retry(self):
        def foreign(phase, env, cid, *args):
            if phase == "test":
                self.api.records[cid]["custom_tags"]["CI_PROFILE"] = "different"
                return 75
            return 0
        self.adapter.run_workload.side_effect = foreign
        with self.assertRaisesRegex(attempts.Failure, "foreign cluster identity"):
            self.run_row()
        with self.assertRaisesRegex(attempts.Failure, "foreign cluster identity"):
            self.post()
        self.assertEqual(self.api.writes(), ["create"])

    def test_native_cleanup_does_not_adopt_a_legacy_cluster(self):
        name = "gha-42-1-17.3-CI_PART2-aws2-1"
        legacy = attempts.managed_tags("aws2", name, ".github/workflows/databricks-ci.yml")
        self.assertEqual(legacy, {"CI_MANAGED_BY": "cudf-spark-databricks-ci", "CI_REPOSITORY": "NVIDIA/cudf-spark",
                                  "CI_WORKFLOW": ".github/workflows/databricks-ci.yml",
                                  "CI_PROFILE": "aws2", "CI_BUILD_TAG": name})
        self.run_row()
        record = self.api.records["fixture-1"]
        for key in ("CI_MANAGED_BY", "CI_WORKFLOW", "CI_BUILD_TAG"):
            with self.subTest(key=key), patch.dict(record["custom_tags"], {key: legacy[key]}), self.assertRaisesRegex(
                    attempts.Failure, "foreign cluster identity"):
                self.post()
        self.assertEqual(self.api.writes(), ["create"])

    def test_post_reconciles_ambiguous_purge_without_replay(self):
        def interrupted(method, path, **data):
            result = self.api.api(method, path, **data)
            if path.endswith("/permanent-delete"):
                raise attempts.https.TransientRequest("response lost")
            return result
        self.client.return_value = interrupted
        self.adapter.run_workload.return_value = 12
        with self.assertRaisesRegex(attempts.Failure, "Build failed.*12.*cleanup: response lost"):
            self.run_row()
        self.post()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_api_denial_is_not_missing_and_cannot_authorize_replacement(self):
        def denied(method, path, **data):
            if path.endswith("/get") and not self.api.records:
                raise RuntimeError("GET cluster: HTTP 404 (unclassified)")
            return self.api.api(method, path, **data)
        self.client.return_value = denied
        self.api.startups = [{"state": "TERMINATED", "termination_reason": {
            "code": "CLOUD_PROVIDER_RESOURCE_STOCKOUT"}}]
        with self.assertRaisesRegex(attempts.Failure, "STOCKOUT.*HTTP 404"):
            self.run_row()
        self.assertEqual(self.api.writes(), ["create", "permanent-delete"])

    def test_accepted_purge_requires_complete_inventory_on_invalid_get(self):
        target = {"cluster_id": "fixture-1", "state": "TERMINATED"}
        other = {"cluster_id": "other"}
        listing = Mock(side_effect=[
            {"clusters": [other], "next_page_token": "next"}, {"clusters": [target]},
            {"clusters": [other], "next_page_token": "next"}, {},
        ])

        def workspace(method, path, **fields):
            if path.endswith("/get") and not self.api.records:
                raise attempts.https.InvalidClusterParameter("GET: HTTP 400 INVALID_PARAMETER_VALUE")
            if path.endswith("/list"):
                self.assertEqual(method, "GET")
                return listing(fields)
            return self.api.api(method, path, **fields)
        self.client.return_value = workspace
        self.run_row()
        self.post()
        self.assertEqual([c.args[0].get("page_token") for c in listing.call_args_list],
                         [None, "next", None, "next"])
        self.assertTrue((self.args.state_dir / "cleanup-complete").is_file())
        self.post()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_unconfirmed_inventory_can_be_retried_without_repeating_purge(self):
        listing = Mock(side_effect=[RuntimeError("list denied"), {"clusters": []}])

        def workspace(method, path, **fields):
            if path.endswith("/get") and not self.api.records:
                raise attempts.https.InvalidClusterParameter("GET: HTTP 400 INVALID_PARAMETER_VALUE")
            if path.endswith("/list"):
                return listing()
            return self.api.api(method, path, **fields)
        self.client.return_value = workspace
        self.run_row()
        with self.assertRaisesRegex(RuntimeError, "list denied"):
            self.post()
        self.post()
        self.assertEqual(listing.call_count, 2)
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_invalid_get_after_lost_purge_response_cannot_use_list(self):
        def ambiguous(method, path, **fields):
            if path.endswith("/get") and not self.api.records:
                raise attempts.https.InvalidClusterParameter("GET: HTTP 400 INVALID_PARAMETER_VALUE")
            result = self.api.api(method, path, **fields)
            if path.endswith("/permanent-delete"):
                raise attempts.https.TransientRequest("purge response lost")
            return result
        self.client.return_value = ambiguous
        self.run_row()
        with self.assertRaisesRegex(attempts.https.TransientRequest, "purge response lost"):
            self.post()
        with self.assertRaisesRegex(attempts.https.InvalidClusterParameter, "INVALID_PARAMETER_VALUE"):
            self.post()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])
        self.assertFalse((self.args.state_dir / "cleanup-complete").exists())

    def test_invalid_or_incomplete_list_never_proves_absence(self):
        for page in ({"clusters": None}, {"clusters": [{}]}, {"message": "bad response"},
                     {"clusters": [{"cluster_id": " "}]}, {"clusters": [], "has_more": True},
                     {"clusters": [{"cluster_id": "fixture-1", "state": "RUNNING"}]},
                     {"next_page_token": "repeated"}, {"next_page_token": None}):
            with self.subTest(page=page), self.assertRaises(attempts.Failure):
                attempts.absent_from_inventory(lambda _: page, "fixture-1", float("inf"))
        listing = Mock(return_value={})
        with patch.object(attempts.time, "monotonic", side_effect=[1, 3]), self.assertRaisesRegex(
                attempts.Failure, "time or page limit"):
            attempts.absent_from_inventory(listing, "fixture-1", 2)
        listing.assert_called_once()

    def test_invalid_get_before_purge_does_not_trigger_listing_or_deletion(self):
        def workspace(method, path, **fields):
            if path.endswith("/get"):
                raise attempts.https.InvalidClusterParameter("GET: HTTP 400 INVALID_PARAMETER_VALUE")
            return self.api.api(method, path, **fields)
        self.client.return_value = workspace
        with self.assertRaisesRegex(attempts.Failure, "cleanup: GET: HTTP 400 INVALID_PARAMETER_VALUE"):
            self.run_row()
        self.assertEqual(self.api.writes(), ["create"])

    def test_malformed_purge_acknowledgement_does_not_authorize_inventory(self):
        def workspace(method, path, **fields):
            if path.endswith("/get") and not self.api.records:
                raise attempts.https.InvalidClusterParameter("GET: HTTP 400 INVALID_PARAMETER_VALUE")
            result = self.api.api(method, path, **fields)
            return {"error_code": "INVALID_PARAMETER_VALUE"} if path.endswith("/permanent-delete") else result
        self.client.return_value = workspace
        self.run_row()
        with self.assertRaisesRegex(attempts.Failure, "purge acceptance not confirmed"):
            self.post()
        with self.assertRaises(attempts.https.InvalidClusterParameter):
            self.post()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])

    def test_ordinary_test_failure_and_cancellation_do_not_reallocate(self):
        self.adapter.run_workload.side_effect = [0, 76]
        with self.assertRaisesRegex(attempts.Failure, "Test failed .*76"):
            self.run_row()
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"])
        self.post()
        self.args.operation = "run"
        self.args.state_dir = self.root / "next"
        def cancel(phase, env, cid, *args):
            if phase == "test":
                self.api.records[cid].update(state="TERMINATED", termination_reason={
                    "code": "CLOUD_PROVIDER_RESOURCE_STOCKOUT"})
                return 143
            return 0
        self.adapter.run_workload.side_effect = cancel
        with self.assertRaisesRegex(attempts.Failure, "Test failed .*143"):
            self.run_row()
        self.assertEqual(len(self.api.specs), 2)

    def test_provider_corroborated_test_failure_is_reported_but_not_retried(self):
        def fail(phase, env, cid, *args):
            if phase == "test" and cid == "fixture-1":
                self.api.records[cid].update(state="TERMINATED", termination_reason={
                    "code": "CLOUD_PROVIDER_RESOURCE_STOCKOUT", "type": "CLIENT_ERROR"})
                return 1
            return 0
        self.adapter.run_workload.side_effect = fail
        with self.assertRaisesRegex(attempts.Failure, "Test exit=1.*STOCKOUT"):
            self.run_row()
        self.post()
        self.assertEqual(self.api.writes(), ["create", "permanent-delete"])
        self.assertIsNone(attempts.confirmed_infra({"state": "RUNNING", "termination_reason": {
            "code": "CLOUD_PROVIDER_RESOURCE_STOCKOUT"}}))
        self.assertIsNone(attempts.confirmed_infra({"state": "TERMINATED", "termination_reason": {
            "code": "BOOTSTRAP_TIMEOUT", "type": "CLIENT_ERROR"}}))

    def test_post_rejects_lost_or_changed_identity(self):
        self.run_row()
        with patch.dict(attempts.os.environ, GITHUB_RUN_ATTEMPT="2"):
            with self.assertRaisesRegex(attempts.Failure, "ownership"):
                self.post()
        path = self.args.state_dir / "aws2-1/state.json"
        state = json.loads(path.read_text())
        path.write_text(json.dumps({**state, "cluster_id": "other"}))
        with self.assertRaisesRegex(attempts.Failure, "ID changed"):
            self.post()
        path.unlink()
        with self.assertRaisesRegex(attempts.Failure, "Missing or unreadable cluster state"):
            self.post()
        self.assertFalse((self.args.state_dir / "cleanup-complete").exists())

    def test_rejects_non_native_or_unprotected_event_before_workspace_access(self):
        wf = f"{attempts.REPO}/.github/workflows/gpu-premerge.yml@"
        for invalid in ({"GITHUB_REPOSITORY": "example/cudf-spark"},
                        {"GITHUB_WORKFLOW_REF": f"example/cudf-spark/.github/workflows/gpu-premerge.yml@{COPY_REF}"},
                        {"GITHUB_WORKFLOW_REF": f"{attempts.REPO}/.github/workflows/gpu-ci.yml@{COPY_REF}"},
                        {"GITHUB_WORKFLOW_REF": f"{attempts.REPO}/.github/workflows/other.yml@{COPY_REF}"},
                        {"GITHUB_WORKFLOW_REF": wf + "refs/heads/pull-request/53"},
                        {"GITHUB_WORKFLOW_REF": f"{attempts.REPO}/.github/workflows/databricks-ci.yml@refs/heads/main"},
                        {"GITHUB_REF_PROTECTED": "false"}, {"GITHUB_REF_PROTECTED": ""},
                        {"GITHUB_ACTOR": "maintainer", "GITHUB_TRIGGERING_ACTOR": "copy-pr-bot[bot]"},
                        {"GITHUB_EVENT_NAME": "pull_request_target"}, {"GITHUB_EVENT_NAME": "workflow_dispatch"},
                        {"GITHUB_EVENT_NAME": "workflow_run"}):
            for operation in ("run", "cleanup"):
                with self.subTest(invalid=invalid, operation=operation), patch.dict(attempts.os.environ, invalid):
                    self.args.operation = operation
                    with self.assertRaisesRegex(attempts.Failure, "protected copy-bot GPU"):
                        self.run_row()
        for ref in ("refs/pull/52/merge", "refs/heads/main", "refs/heads/pull-request/052",
                    "refs/heads/pull-request/0", COPY_REF + "/other", "refs/tags/pull-request/52"):
            with self.subTest(ref=ref), patch.dict(attempts.os.environ, GITHUB_REF=ref, GITHUB_WORKFLOW_REF=wf + ref):
                for operation in ("run", "cleanup"):
                    self.args.operation = operation
                    with self.assertRaisesRegex(attempts.Failure, "protected copy-bot GPU"):
                        self.run_row()
        self.discover.assert_not_called()
        self.assertEqual(self.adapter.mock_calls, [])
        self.client.assert_not_called()
        self.assertFalse(self.args.state_dir.exists())

    def test_delta_lake_only_lifecycle_cleanup_retry_and_invalid_mode(self):
        self.discover.return_value = {"17.3": "4.0.0", "18.3": "4.1.0"}
        for runtime in ("17.3", "18.3"):
            with self.subTest(runtime=runtime):
                self.args.operation = "run"
                self.args.runtime = runtime
                self.args.mode = "DELTA_LAKE_ONLY"
                self.args.state_dir = self.root / f"delta-{runtime}"
                self.run_row()
                config = self.api.specs[-1]
                expected_name = f"gpu-ci-42-1-{runtime}-DELTA_LAKE_ONLY-aws2-1"
                self.assertEqual(config["cluster_name"], expected_name)
                self.assertEqual(config["custom_tags"]["CI_BUILD_TAG"], expected_name)
                self.assertEqual(self.adapter.attempt_env.call_args.args[3], "DELTA_LAKE_ONLY")
                self.post()
                self.post()
                self.assertTrue((self.args.state_dir / "cleanup-complete").is_file())
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"] * 2)

        # Failed DELTA_LAKE_ONLY attempt cleans up and retries only with an exact matching retry slot.
        self.args.operation = "run"
        self.args.runtime, self.args.mode = "17.3", "DELTA_LAKE_ONLY"
        self.args.state_dir = self.root / "delta-fail-1"
        self.adapter.run_workload.side_effect = [0, 12]
        with self.assertRaisesRegex(attempts.Failure, "Test failed"):
            self.run_row()
        self.post()
        for bad_slot in ("", "42:2:17.3:CI_PART2", "42:2:18.3:DELTA_LAKE_ONLY"):
            self.args.operation = "run"
            self.args.state_dir = self.root / f"delta-bad-{bad_slot or 'empty'}"
            with self.subTest(bad_slot=bad_slot), patch.dict(
                    attempts.os.environ, GITHUB_RUN_ATTEMPT="2", DB_RETRY_SLOT=bad_slot), \
                    self.assertRaisesRegex(attempts.Failure, "rerun"):
                self.run_row()
        self.args.operation = "run"
        self.args.state_dir = self.root / "delta-retry-2"
        self.adapter.run_workload.side_effect = None
        with patch.dict(attempts.os.environ, GITHUB_RUN_ATTEMPT="2", DB_RETRY_SLOT="42:2:17.3:DELTA_LAKE_ONLY"):
            self.run_row()
            self.post()
        self.assertEqual(self.api.specs[-1]["cluster_name"], "gpu-ci-42-2-17.3-DELTA_LAKE_ONLY-aws2-1")
        self.assertEqual(self.api.writes(), ["create", "delete", "permanent-delete"] * 4)

        # Invalid modes fail before workspace access in both run_row and CLI main.
        self.client.reset_mock()
        for bad_mode in ("DEFAULT", "CI_PART3", "PYARROW_ONLY"):
            self.args.operation = "run"
            self.args.mode = bad_mode
            self.args.state_dir = self.root / f"bad-{bad_mode}"
            with self.subTest(bad_mode=bad_mode), self.assertRaisesRegex(attempts.Failure, "Unsupported Databricks test mode"):
                self.run_row()
        self.client.assert_not_called()
        output = self.root / "delta-main-output"
        output.write_text("")
        self.args.state_dir = self.root / "delta-cli"
        with patch.object(sys, "argv", ["attempts.py", "run", "--runtime", "18.3", "--mode", "DELTA_LAKE_ONLY",
                                        "--candidate", str(self.args.candidate), "--merge-sha", self.args.merge_sha,
                                        "--state-dir", str(self.args.state_dir)]), \
                patch.dict(sys.modules, workload=self.adapter), patch.object(attempts.signal, "signal"), \
                patch.dict(attempts.os.environ, GITHUB_OUTPUT=str(output)):
            attempts.main()
        with contextlib.redirect_stderr(io.StringIO()), \
                patch.object(sys, "argv", ["attempts.py", "run", "--runtime", "18.3", "--mode", "DEFAULT",
                                           "--state-dir", str(self.root / "cli-bad")]), \
                patch.dict(sys.modules, workload=self.adapter), self.assertRaises(SystemExit) as exited:
            attempts.main()
        self.assertEqual(exited.exception.code, 2)

    def test_build_only_and_targeted_lifecycle_targets_validation_and_retry(self):
        self.discover.return_value = {"17.3": "4.0.0", "18.3": "4.1.0"}
        self.adapter.attempt_env.side_effect = (
            lambda profile, runtime, spark, mode, reduced, scratch, targets=None: {
                **self.env,
                "EXTRA_ENVS": f"TEST_MODE={mode},REDUCED_IT={str(reduced).lower()}",
                **({"DB_TARGETS_JSON": json.dumps(targets)} if targets is not None else {}),
            }
        )

        # BUILD_ONLY executes only the build phase and skips test phase cleanly.
        self.args.operation = "run"
        self.args.runtime, self.args.mode = "17.3", "BUILD_ONLY"
        self.args.targets_json = None
        self.args.state_dir = self.root / "build-only-173"
        self.run_row()
        self.assertEqual([c.args[0] for c in self.adapter.run_workload.call_args_list], ["build"])
        self.assertEqual(self.api.specs[-1]["cluster_name"], "gpu-ci-42-1-17.3-BUILD_ONLY-aws2-1")
        self.post()
        self.assertTrue((self.args.state_dir / "cleanup-complete").is_file())

        # TARGETED validates --targets-json, forwards targets to attempt_env, runs build+test, and honors retry slot.
        self.adapter.run_workload.reset_mock()
        self.args.operation = "run"
        self.args.runtime, self.args.mode = "18.3", "TARGETED"
        self.args.targets_json = json.dumps(["csv_test.py::test_a", "parquet_test.py"])
        self.args.state_dir = self.root / "targeted-183"
        self.run_row()
        self.assertEqual([c.args[0] for c in self.adapter.run_workload.call_args_list], ["build", "test"])
        self.assertEqual(self.adapter.attempt_env.call_args.kwargs["targets"], ["csv_test.py::test_a", "parquet_test.py"])
        self.assertEqual(self.api.specs[-1]["cluster_name"], "gpu-ci-42-1-18.3-TARGETED-aws2-1")
        self.post()

        # Failed TARGETED run retries only with exact DB_RETRY_SLOT.
        self.args.operation = "run"
        self.args.state_dir = self.root / "targeted-fail-1"
        self.adapter.run_workload.side_effect = [0, 12]
        with self.assertRaisesRegex(attempts.Failure, "Test failed"):
            self.run_row()
        self.post()
        for bad_slot in ("", "42:2:18.3:CI_PART1", "42:2:17.3:TARGETED"):
            self.args.operation = "run"
            self.args.state_dir = self.root / f"targeted-bad-{bad_slot or 'empty'}"
            with self.subTest(bad_slot=bad_slot), patch.dict(
                    attempts.os.environ, GITHUB_RUN_ATTEMPT="2", DB_RETRY_SLOT=bad_slot), \
                    self.assertRaisesRegex(attempts.Failure, "rerun"):
                self.run_row()
        self.args.operation = "run"
        self.args.state_dir = self.root / "targeted-retry-2"
        self.adapter.run_workload.side_effect = None
        with patch.dict(attempts.os.environ, GITHUB_RUN_ATTEMPT="2", DB_RETRY_SLOT="42:2:18.3:TARGETED"):
            self.run_row()
            self.post()
        self.assertEqual(self.api.specs[-1]["cluster_name"], "gpu-ci-42-2-18.3-TARGETED-aws2-1")

        # Invalid --targets-json fails closed before any workspace call.
        self.client.reset_mock()
        for mode, bad_json in (
            ("TARGETED", None), ("TARGETED", "[]"), ("TARGETED", "{not-json"),
            ("TARGETED", '["../bad_test.py"]'), ("CI_PART1", '["csv_test.py"]'),
            ("BUILD_ONLY", '["csv_test.py"]'),
        ):
            self.args.operation = "run"
            self.args.mode = mode
            self.args.targets_json = bad_json
            self.args.state_dir = self.root / f"bad-targets-{mode}-{abs(hash(bad_json))}"
            with self.subTest(mode=mode, bad_json=bad_json), \
                    self.assertRaisesRegex(attempts.Failure, "Invalid Databricks targets"):
                self.run_row()
        self.client.assert_not_called()

        # CLI accepts --mode TARGETED --targets-json and --mode BUILD_ONLY.
        output = self.root / "targeted-cli-out"
        output.write_text("")
        for cli_mode, extra_args in (
            ("BUILD_ONLY", []),
            ("TARGETED", ["--targets-json", '["csv_test.py::test_a"]']),
        ):
            cli_dir = self.root / f"cli-{cli_mode}"
            with self.subTest(cli_mode=cli_mode), \
                    patch.object(sys, "argv", ["attempts.py", "run", "--runtime", "17.3", "--mode", cli_mode,
                                               "--candidate", str(self.args.candidate), "--merge-sha", self.args.merge_sha,
                                               "--state-dir", str(cli_dir), *extra_args]), \
                    patch.dict(sys.modules, workload=self.adapter), patch.object(attempts.signal, "signal"), \
                    patch.dict(attempts.os.environ, GITHUB_OUTPUT=str(output)):
                attempts.main()
