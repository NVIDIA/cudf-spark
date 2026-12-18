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

"""Run the pinned project's launchers on the driver, with trusted capture and source verification."""

import base64
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET


HOME = Path("/home/ubuntu")
SOURCE = HOME / "spark-rapids"
MARKERS = HOME / ".databricks-fallback"
DBR_VERSION = Path("/databricks/DBR_VERSION")
PUBLIC = "https://github.com/NVIDIA/cudf-spark.git"
SUBMODULES = {"thirdparty/parquet-testing": "https://github.com/apache/parquet-testing.git",
              "thirdparty/spark-rapids-common": "https://github.com/NVIDIA/spark-rapids-common.git"}
PATH = "/databricks/python/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
TEST_MODES = ("CI_PART1", "CI_PART2", "DELTA_LAKE_ONLY", "TARGETED", "BUILD_ONLY")
TEST_TYPES = ("developer", "pre-commit", "nightly")
TARGET_RE = re.compile(r"(?:[a-z0-9_]+/)*[a-z0-9_]+_test\.py(?:::test_[a-zA-Z0-9_]+)?")
MAX_TARGETS = 256
PLUGIN_JAR_RE = re.compile(r"(?:cudf-spark|rapids-4-spark)_2\.13-.+\.jar")
# Extra build-phase minutes for the Scala unit tests that build.sh runs when RUN_UNIT_TESTS=true
UNIT_TEST_MINUTES = 60
CI_PART2_BASE_FILES = frozenset({
    "json_test.py", "get_json_test.py", "orc_test.py", "parquet_test.py",
    "parquet_testing_test.py", "sort_test.py", "window_function_test.py",
})


def gitlinks(tree):
    """Extract submodule pins from git ls-tree output, rejecting unsafe paths and special files."""
    links = {}
    for record in tree.rstrip(b"\0").split(b"\0"):
        meta, name = record.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = os.fsdecode(name)
        if (not path.isprintable() or "\\" in path
                or any(p.lower() in ("", ".", "..", ".git") for p in path.split("/"))):
            raise ValueError("Unsafe source path")
        if mode == b"160000" and kind == b"commit":
            links[path] = oid.decode()
        elif kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError("Unsupported source link or special file")
    return links


def validate_source(source):
    """Require a pinned project revision and a commit for each expected submodule."""
    if (not isinstance(source, dict) or set(source) != {"revision", "submodules"}
            or not isinstance(source["submodules"], dict) or source["submodules"].keys() != SUBMODULES.keys()
            or any(not isinstance(s, str) or not re.fullmatch("[0-9a-f]{40}", s)
                   for s in (source["revision"], *source["submodules"].values()))):
        raise ValueError("Invalid source manifest")


def validate_targets(targets, *, mode, phase):
    """Validate optional targeted pytest node IDs/files for TARGETED and DELTA_LAKE_ONLY modes."""
    if targets is None:
        if phase == "test" and mode == "TARGETED":
            raise ValueError("Invalid phase inputs")
        return None
    if mode not in ("TARGETED", "DELTA_LAKE_ONLY"):
        raise ValueError("Invalid phase inputs")
    if (not isinstance(targets, list) or not 1 <= len(targets) <= MAX_TARGETS
            or any(not isinstance(t, str) or not TARGET_RE.fullmatch(t) for t in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("Invalid phase inputs")
    return list(targets)


def checkout(source, destination):
    """Fetch the pinned project and submodules from their public remotes into a fresh directory."""
    validate_source(source)
    destination = destination.parent.resolve() / destination.name
    destination.mkdir(mode=0o700)  # A fresh, caller-owned cluster; never reuse an earlier build tree.
    with tempfile.TemporaryDirectory() as git_home:
        env = {"PATH": os.defpath, "HOME": git_home, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
               "GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "https", "GIT_LFS_SKIP_SMUDGE": "1"}

        def git(repo, *args):
            """Run Git with isolated configuration and hooks disabled, returning its stdout."""
            return subprocess.check_output(["git", "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
                                            "-C", str(repo), *args], env=env, stderr=subprocess.DEVNULL, timeout=240)

        def fetch(repo, url, pin, expected_links):
            """Verify the fetched commit and its submodule pins before checking it out."""
            git(repo, "init", "--quiet", "--template=")
            git(repo, "fetch", "--quiet", "--depth=1", "--no-tags", url, pin)
            if git(repo, "rev-parse", "FETCH_HEAD").strip().decode() != pin:
                raise ValueError("Remote revision mismatch")
            if gitlinks(git(repo, "ls-tree", "-rz", pin)) != expected_links:
                raise ValueError("Remote submodules mismatch")
            git(repo, "checkout", "--quiet", "--detach", pin)

        fetch(destination, PUBLIC, source["revision"], source["submodules"])
        for path, url in SUBMODULES.items():
            pin = source["submodules"][path]
            sub = destination / path
            if sub.resolve() != sub or not sub.is_dir() or any(sub.iterdir()):
                raise ValueError("Remote submodule identity mismatch")
            fetch(sub, url, pin, {})


def verify_checkout(source, destination):
    """Check the repository roots and HEADs left by the build before running tests."""
    destination = destination.parent.resolve() / destination.name
    for path, pin in [("", source["revision"]), *source["submodules"].items()]:
        repo = destination / path
        identity = subprocess.check_output(["git", "--no-replace-objects", "-C", str(repo), "rev-parse",
                                            "--show-toplevel", "HEAD"], stderr=subprocess.DEVNULL, timeout=30,
                                           env={"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull,
                                                "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": ""})
        if repo.resolve() != repo or identity.splitlines() != [os.fsencode(repo), pin.encode("ascii")]:
            raise ValueError("Wrong build tree at test time")


def verify_build_jar(dist_dir):
    """Verify build.sh produced a non-empty shaded plugin JAR under scala2.13/dist/target."""
    jars = [
        p for p in dist_dir.glob("*.jar")
        if p.is_file() and not p.is_symlink() and p.stat().st_size > 0
        and PLUGIN_JAR_RE.fullmatch(p.name)
        and not p.name.endswith(("-sources.jar", "-javadoc.jar", "-tests.jar"))
    ]
    if not jars:
        raise ValueError("Missing or empty shaded plugin JAR in scala2.13/dist/target")


def _junit_target_keys(case, required_files, test_root):
    """Map a JUnit testcase element to the file target and optional top-level node ID it satisfies."""
    classname = (case.get("classname") or "").strip()
    parts = [p for p in classname.split(".") if p]
    if not parts:
        return set()
    if len(parts) >= 4 and parts[:4] == ["integration_tests", "src", "main", "python"]:
        parts = parts[4:]
    elif len(parts) >= 3 and parts[:3] == ["src", "main", "python"]:
        parts = parts[3:]
    if not parts:
        return set()

    rel_file = None
    is_class_method = False
    for end in range(len(parts), 0, -1):
        candidate = "/".join(parts[:end]) + ".py"
        if candidate in required_files or (test_root / candidate).is_file():
            rel_file = candidate
            is_class_method = end < len(parts)
            break
    if rel_file is None:
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].endswith("_test") or parts[idx].startswith("test_"):
                rel_file = "/".join(parts[:idx + 1]) + ".py"
                is_class_method = idx + 1 < len(parts)
                break
    if rel_file is None:
        rel_file = f"{parts[-1]}.py"

    keys = {rel_file}
    name = (case.get("name") or "").split("[", 1)[0]
    if name and not is_class_method:
        keys.add(f"{rel_file}::{name}")
    return keys


def junit(root, *, exclude=()):
    """Return aggregate case counts and whether any pytest invocation executed no cases."""
    total = skipped = failed = 0
    empty_report = False
    for path in sorted(p for p in root.glob("run_dir*/TEST-pytest-*.xml") if p not in exclude):
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Invalid pytest report")
        before = total - skipped
        for case in ET.parse(path).getroot().iter("testcase"):
            total += 1
            skipped += case.find("skipped") is not None
            failed += case.find("failure") is not None or case.find("error") is not None
        empty_report |= total - skipped == before
    return [total, skipped, failed], empty_report


def unit_junit(root):
    """Return aggregate case counts from the ScalaTest reports of the parallel unit-test runner."""
    total = skipped = failed = 0
    for path in sorted(root.glob("spark*/surefire-reports/wave-*/TEST-*.xml")):
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Invalid unit test report")
        for case in ET.parse(path).getroot().iter("testcase"):
            total += 1
            skipped += case.find("skipped") is not None
            failed += case.find("failure") is not None or case.find("error") is not None
    return [total, skipped, failed]


def junit_targeted(root, targets, test_root, *, exclude=()):
    """Verify targeted JUnit reports and return counts, empty flag, missing targets, and all-skipped targets."""
    reports = sorted(p for p in root.glob("run_dir*/TEST-pytest-*.xml") if p not in exclude)
    required = set(targets)
    if not reports:
        return [0, 0, 0], True, required, required
    required_files = {item.split("::", 1)[0] for item in required}
    total = skipped = failed = 0
    empty_xml = False
    executed_keys, skipped_keys = set(), set()
    for path in reports:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Invalid pytest report")
        cases = list(ET.parse(path).getroot().iter("testcase"))
        if not cases:
            empty_xml = True
        for case in cases:
            is_skipped = case.find("skipped") is not None
            has_problem = case.find("failure") is not None or case.find("error") is not None
            total += 1
            skipped += is_skipped
            failed += has_problem
            if has_problem:
                continue
            seen = skipped_keys if is_skipped else executed_keys
            seen.update(_junit_target_keys(case, required_files, test_root))
    missing = required - executed_keys - skipped_keys
    skipped_only = required - executed_keys
    return [total, skipped, failed], empty_xml, missing, skipped_only


def verify_readiness(required_names):
    """Verify each required Spark readiness marker exists with exact READY payload."""
    verified = []
    for name in required_names:
        marker = MARKERS / f"spark-readiness-{name}.json"
        if (not marker.is_file() or marker.is_symlink() or marker.stat().st_size > 4096 or
                json.loads(marker.read_bytes()) != {"phase": "READY", "runtime": name}):
            raise ValueError("Readiness not confirmed")
        verified.append(name)
    return verified


def fallback_modes_for(mode, targets, source_root, *, env=None):
    """Choose the full-mode pass(es) required for an in-place fallback when targeted cases all skip."""
    if mode == "DELTA_LAKE_ONLY":
        return ("DELTA_LAKE_ONLY",)
    part2_files = set(CI_PART2_BASE_FILES)
    use_timed = (
        env is not None
        and env.get("TEST_TYPE") == "pre-commit"
        and not env.get("LOCAL_JAR_PATH")
        and not env.get("TESTS")
        and env.get("DB_TEST_LAYOUT", "legacy") == "timed"
    )
    if use_timed:
        split_list = source_root / "jenkins/databricks/premerge-part2-modules.txt"
        try:
            for line in split_list.read_text(encoding="utf-8").splitlines():
                item = line.strip()
                if item and not item.startswith("#"):
                    part2_files.add(item)
        except OSError:
            return ("CI_PART2", "CI_PART1")
    target_files = {t.split("::", 1)[0] for t in targets}
    if target_files <= part2_files:
        return ("CI_PART2",)
    if target_files.isdisjoint(part2_files):
        return ("CI_PART1",)
    return ("CI_PART2", "CI_PART1")


def stage_launchers(revision, phase, work):
    """Copy the phase scripts from pinned Git blobs rather than the mutable build tree."""
    # Build output can modify the checkout. Read the selected Git blobs for both phases.
    names = ("build.sh",) if phase == "build" else ("test.sh", "spark_readiness.sh", "run-test-command.sh")
    for name in names:
        with (work / name).open("xb") as out:
            subprocess.run(["git", "--no-replace-objects", "-C", str(SOURCE), "cat-file", "blob",
                            f"{revision}:jenkins/databricks/{name}"], stdout=out, check=True, timeout=30,
                           stderr=subprocess.DEVNULL, env={"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull,
                                                          "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": ""})


def _read_console(path):
    """Read a bounded 4-stream base64 console.json produced by capture_console.py, or None."""
    cap = 512 * 1024
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > cap:
                return None
            data = stream.read(cap + 1)
        if len(data) > cap:
            return None
        raw = json.loads(data)
        if not isinstance(raw, list) or len(raw) != 4 or not all(isinstance(s, str) for s in raw):
            return None
        streams = []
        for encoded, max_kb in zip(raw, (129, 129, 33, 33)):
            chunk = base64.b64decode(encoded, validate=True)
            if len(chunk) > max_kb * 1024:
                return None
            streams.append(chunk)
        return streams
    except (OSError, ValueError):
        return None


def _merge_consoles(destination, passes):
    """Merge bounded per-pass console streams into destination while preserving filter framing."""
    limits = (128 * 1024, 128 * 1024, 32 * 1024, 32 * 1024)
    merged = []
    for idx, limit in enumerate(limits):
        non_empty = [(label, streams[idx]) for label, streams in passes if streams and streams[idx]]
        if not non_empty:
            merged.append(b"")
            continue
        per_pass = (limit - (len(non_empty) - 1)) // len(non_empty)
        parts = []
        for label, data in non_empty:
            header = f"=== {label} ===\n".encode("utf-8")
            if len(header) + len(data) <= per_pass:
                parts.append(header + data)
                continue
            max_marker = f"[... {len(data)} bytes omitted ...]\n".encode("ascii")
            avail = per_pass - len(header) - len(max_marker)
            kept = data[-(avail + 1):].partition(b"\n")[2] if avail > 0 else b""
            omitted = len(data) - len(kept)
            marker = f"[... {omitted} bytes omitted ...]\n".encode("ascii")
            parts.append(header + marker + kept)
        merged.append(b"\n".join(parts))
    payload = json.dumps([base64.b64encode(c).decode("ascii") for c in merged]).encode("ascii")
    tmp = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(payload)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.replace(tmp, destination)
    except OSError:
        pass


def run_phase(plan, files, work):
    """Run one build or test phase and report its exit code and verification evidence."""
    phase, mode, runtime = plan["phase"], plan["mode"], plan["runtime"]
    unit_tests = plan.get("unit_tests", False)
    if (phase not in ("build", "test") or mode not in TEST_MODES
            or (phase == "test" and mode == "BUILD_ONLY")
            or (phase == "test" and plan.get("test_type") not in TEST_TYPES)
            or type(unit_tests) is not bool or (unit_tests and (phase, mode) != ("build", "CI_PART1"))
            or type(plan["reduced"]) is not bool or not re.fullmatch(r"\d+\.\d+", runtime)
            or not re.fullmatch(r"\d+\.\d+\.\d+", plan["spark"])):
        raise ValueError("Invalid phase inputs")
    targets = validate_targets(plan.get("targets"), mode=mode, phase=phase)
    validate_source(plan["source"])
    rc, counts, unit_counts, ready, stage, detail = 0, None, None, [], "runtime", None
    targeted_skipped_ok = False
    try:
        if DBR_VERSION.read_text().strip() != runtime:
            raise ValueError("Unexpected Databricks runtime")
        for name, content in files.items():
            with (work / name).open("x", encoding="utf-8") as out:
                out.write(content)
        env = {"PATH": PATH, "HOME": str(HOME), "LANG": "C.UTF-8", "DB_HOME": "/databricks",
               "BASE_SPARK_VERSION": plan["spark"], "TEST_MODE": mode, "REDUCED_IT": str(plan["reduced"]).lower(),
               "DEBIAN_FRONTEND": "noninteractive"}
        command = ["bash", str(work / (phase + ".sh"))]
        logs = work / "console.json"
        capture = ["/usr/bin/python3", "-I", str(work / "capture.py"), str(logs)]
        reports = SOURCE / "scala2.13/integration_tests/target"
        test_root = SOURCE / "integration_tests/src/main/python"
        if phase == "build":
            stage = "checkout"
            checkout(plan["source"], SOURCE)
            if unit_tests:
                env["RUN_UNIT_TESTS"] = "true"
        else:
            stage = "test-inputs"
            verify_checkout(plan["source"], SOURCE)
            if any(reports.glob("run_dir*/TEST-pytest-*.xml")):
                raise ValueError("Refusing stale pytest evidence")
            if targets is not None:
                for target in targets:
                    candidate = test_root / target.split("::", 1)[0]
                    if not candidate.is_file() or candidate.is_symlink():
                        raise ValueError(f"Unknown targeted pytest file: {target}")
                env["DB_TARGET_TESTS"] = " ".join(targets)
            MARKERS.mkdir(mode=0o700)
            # Match run-test-command.sh's measured split explicitly so fallback routing and test.sh always agree.
            env.update(SPARK_STARTUP_CHECK=str(work / "spark_readiness.sh"), TEST_TYPE=plan["test_type"],
                       DB_TEST_LAYOUT="timed")
            capture = ["bash", str(work / "run-test-command.sh"), *capture]
        stage_launchers(plan["source"]["revision"], phase, work)
        stage = phase
        budget_seconds = ((75 + (UNIT_TEST_MINUTES if unit_tests else 0)) if phase == "build" else 270) * 60
        deadline = time.monotonic() + budget_seconds
        rc = subprocess.run(capture + command, cwd=SOURCE if phase == "build" else HOME,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=env, timeout=budget_seconds).returncode
        rc = rc if rc >= 0 else 128 - rc
        if phase == "build":
            if not rc and mode == "BUILD_ONLY":
                verify_build_jar(SOURCE / "scala2.13/dist/target")
            if unit_tests:
                stage = phase if rc else "junit"
                unit_counts = unit_junit(SOURCE / "scala2.13/tests/target")
                # A failed build.sh keeps its own exit; the counts still show which tests ran.
                if not rc and (unit_counts[0] <= unit_counts[1] or unit_counts[2]):
                    raise ValueError("Missing or failed unit tests")
        else:
            # A missing receipt is secondary evidence when the command itself failed.
            failed_command = bool(rc)
            stage = phase if failed_command else "junit"
            if targets is None:
                counts, empty_report = junit(reports)
                if empty_report and not failed_command:
                    detail = "pytest report had no executed cases"
                if empty_report or counts[0] <= counts[1] or counts[2]:
                    raise ValueError("Missing or failed product tests")
                stage = phase if failed_command else "readiness"
                ready = verify_readiness(["databricks", "upstream"] if mode == "CI_PART1" else ["databricks"])
            else:
                counts, empty_xml, missing, skipped_only = junit_targeted(reports, targets, test_root)
                if empty_xml and not failed_command:
                    detail = "pytest report had no executed cases"
                if failed_command or empty_xml or counts[2] or missing:
                    raise ValueError("Missing or failed product tests")
                stage = "readiness"
                ready = verify_readiness(["databricks"])
                if skipped_only:
                    if plan["reduced"]:
                        targeted_skipped_ok = True
                    else:
                        prior_xmls = set(reports.glob("run_dir*/TEST-pytest-*.xml"))
                        fb_modes = fallback_modes_for(mode, targets, SOURCE, env=env)
                        saved_consoles = [(f"targeted ({mode})", _read_console(logs))]
                        fb_total = fb_skipped = fb_failed = 0
                        try:
                            for idx, fb_mode in enumerate(fb_modes):
                                ready = []
                                for marker in MARKERS.glob("spark-readiness-*.json"):
                                    marker.unlink()
                                fb_logs = work / f"console-fb-{idx}.json"
                                fb_capture = ["bash", str(work / "run-test-command.sh"),
                                              "/usr/bin/python3", "-I", str(work / "capture.py"), str(fb_logs)]
                                fb_env = {k: v for k, v in env.items() if k != "DB_TARGET_TESTS"}
                                fb_env["TEST_MODE"] = fb_mode
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    raise subprocess.TimeoutExpired(command, budget_seconds)
                                stage = phase
                                try:
                                    rc = subprocess.run(fb_capture + command, cwd=HOME,
                                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                        stderr=subprocess.DEVNULL, env=fb_env, timeout=remaining).returncode
                                finally:
                                    saved_consoles.append((f"fallback ({fb_mode})", _read_console(fb_logs)))
                                    try:
                                        fb_logs.unlink()
                                    except OSError:
                                        pass
                                rc = rc if rc >= 0 else 128 - rc
                                failed_command = bool(rc)
                                stage = phase if failed_command else "junit"
                                fb_counts, fb_empty = junit(reports, exclude=prior_xmls)
                                prior_xmls |= set(reports.glob("run_dir*/TEST-pytest-*.xml"))
                                fb_total += fb_counts[0]
                                fb_skipped += fb_counts[1]
                                fb_failed += fb_counts[2]
                                counts = [fb_total, fb_skipped, fb_failed]
                                if fb_empty and not failed_command:
                                    detail = "pytest report had no executed cases"
                                if failed_command or fb_empty or fb_counts[0] <= fb_counts[1] or fb_counts[2]:
                                    raise ValueError("Missing or failed product tests")
                                stage = "readiness"
                                verify_readiness(["databricks", "upstream"] if fb_mode == "CI_PART1" else ["databricks"])
                        finally:
                            _merge_consoles(logs, saved_consoles)
                        ready = ["databricks"]
        stage = phase if rc else "complete"
    except subprocess.TimeoutExpired:
        rc = rc or 124
        detail = "timeout"
    except subprocess.CalledProcessError as exc:
        rc = rc or max(1, min(255, exc.returncode))
        detail = "subprocess"
    except (OSError, ValueError, ET.ParseError) as exc:
        rc = rc or 1
        if detail is None:
            detail = f"errno {exc.errno}" if isinstance(exc, OSError) and exc.errno is not None else "invalid evidence"
    result = {"ok": rc == 0, "exit": rc, "stage": stage, "junit": counts, "ready": ready, "detail": detail}
    if unit_tests:
        result["unit_junit"] = unit_counts
    if targeted_skipped_ok:
        result["targeted_skipped_ok"] = True
    return result
