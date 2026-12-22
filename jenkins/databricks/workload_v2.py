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


_JUNIT_FAILURE_SUMMARY_BYTES = 64 * 1024
_JUNIT_FAILURE_INDEX_BYTES = 18 * 1024
_JUNIT_FAILURE_MAX_INDEX = 128
_JUNIT_FAILURE_MAX_CASE_LINES = 80
_JUNIT_FAILURE_MAX_CASE_BYTES = 8192
_JUNIT_FAILURE_MAX_DETAIL_LINES = 520
_JUNIT_BUILD_DISCOVERY_MAX_FILES = 2000
_JUNIT_BUILD_DISCOVERY_MAX_BYTES = 64 * 1024 * 1024
_JUNIT_CAUSE_RE = re.compile(r"^\s*(?:Caused by:|Cause:)")
_JUNIT_ASSERT_RE = re.compile(
    r"^\s*(?:E\s+|AssertionError\b|org\.scalatest\.exceptions\.|TestFailedException\b|SparkException\b)"
)
_JUNIT_PROJECT_RE = re.compile(
    r"(?:com\.nvidia\.spark\.rapids\.|org\.apache\.spark\.sql\.rapids\.|_test\.py:\d+:|Suite\.scala:\d+)"
)
# Mirror console_filter.public_lines multiline private-block boundaries so excerpt selection
# never detaches a secret continuation line from its opening delimiter before controller filtering.
_PRIVATE_SECRET = re.compile(
    r"(?:\b(?:authorization|proxy-authorization|cookie|set-cookie)\s*:|\bBearer\s+[\w+/=-]+|"
    r"\bBasic\s+[A-Za-z0-9+/]{12,}={0,2}\b|"
    r"(?<![a-z0-9])(?:password|passwd|pwd|passphrase|(?:client[_-]?)?secret|api[_-]?key|"
    r"(?:secret[_-]?)?access[_-]?key(?:[_-]?id)?|sig(?:nature)?|(?:sharedaccess)?signature|"
    r"(?:storage)?account[_-]?key|fs\.azure\.account\.key(?:\.[\w.-]+)?|credential[s]?|"
    r"x-amz-security-token|(?:access|refresh|session|id)[_-]?token)[\"']?\s*[:=]|"
    r"token\s*=|[\"']token[\"']\s*:|^\s*token\s*:|--(?:password|token|secret|api-key)\s+\S|"
    r"<(?:password|passphrase|privateKey|secret|token)\b|"
    r"\b(?:gh[pousr]_\w{12,}|github_pat_\w+|glpat-[\w-]{10,}|dapi[\da-f]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"xox[baprs]-[\w-]+|eyJ[\w-]{6,}\.[\w-]+\.[\w-]+|ssh-(?:rsa|ed25519)\s+\S+)|"
    r"^\s*(?:machine\s+\S+\s+|(?:login|password|passwd)\s+\S)|\b(?:Proc-Type|DEK-Info):)", re.I
)
_PRIVATE_COMMAND = re.compile(
    r"^(?:\s*\[[A-Z]+\]\s*)?\s*(?:::[\w-]+(?:[ :]|$)|##(?:vso)?\[|"
    r"(?:export\s+|declare -x\s+)?[A-Z_][A-Z_0-9]*=)"
)
_PRIVATE_ARMOR = re.compile(r"-----(BEGIN|END) [A-Z0-9 ]+-----")
_PRIVATE_RECORD = re.compile(
    r"^(?:\[(?:INFO|WARN(?:ING)?|ERROR|DEBUG|FATAL|JUnit|driver|GPU)\b|"
    r"\d{2,4}[-/]\d\d[-/]\d\d[ T]|=== |Traceback \(|(?:FAIL|ERROR): |"
    r"={5,}\s+(?:FAILURES|ERRORS|short test summary info|"
    r"(?:\d+\s+[a-z]+,\s*)*\d+\s+(?:failed|error|errors|passed|skipped)"
    r"(?:,\s*\d+\s+[a-z]+)*\s+in\s+[0-9.]+s(?:\s+\([0-9:]+\))?)\s+={5,}\s*$)"
)
_PRIVATE_HEREDOC = re.compile(r"<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?")
_PRIVATE_XML = re.compile(r"<(/?)(password|passphrase|privateKey|secret|token)>", re.I)
_PRIVATE_TRACE = re.compile(r"^\s*(?:\[[A-Z]+\]\s*)?(?:\++\s|\$\s|>>>\s|(?:Environment|Environment variables):\s*$)")
_PRIVATE_ENCODED_RECORD = re.compile(r"\[[A-Z]+\]\s+[A-Za-z0-9_+/=-]+\s*")
_PRIVATE_TRUNCATED = re.compile(r"\[\.\.\. \d+ bytes omitted \.\.\.\]")


def _strip_private_blocks(lines):
    """Drop secret, trace, command, and multiline private-block lines before non-contiguous excerpting."""
    kept = []
    clipped = False
    armor = False
    until = None
    private_indent = None
    for raw in lines:
        line = raw.rstrip("\r")
        markers = _PRIVATE_ARMOR.findall(line)
        if markers:
            for marker in markers:
                if marker == "END" and not armor:
                    kept.clear()
                armor = marker == "BEGIN"
            clipped = False
            continue
        if armor:
            continue
        if _PRIVATE_TRUNCATED.fullmatch(line):
            clipped = True
            continue
        if until is not None:
            if until.fullmatch(line.strip()):
                until = None
            continue
        indent = len(line) - len(line.lstrip())
        if private_indent is not None:
            if not line.strip() or indent > private_indent:
                continue
            private_indent = None
        xml = _PRIVATE_XML.search(line)
        if xml and xml[1] == "/":
            kept.clear()
            clipped = False
            continue
        trace = _PRIVATE_TRACE.search(line)
        if trace or _PRIVATE_SECRET.search(line) or _PRIVATE_COMMAND.search(line):
            if trace or line.rstrip().endswith((":", "=")):
                clipped = True
            heredoc = _PRIVATE_HEREDOC.search(line)
            if heredoc:
                until = re.compile(re.escape(heredoc[1]))
            elif xml and "</" + xml[2].lower() + ">" not in line.lower():
                until = re.compile(r".*</" + re.escape(xml[2]) + r">.*", re.I)
            elif line.count("'") % 2 or line.count('"') % 2:
                quote = "'" if line.count("'") % 2 else '"'
                until = re.compile(r".*" + quote + r"[,;)]?")
            elif re.search(r"[:=]\s*[|>][+-]?\s*$", line) or re.match(
                    r"\s*(?:proxy-authorization|authorization|cookie|set-cookie)\s*:", line, re.I):
                private_indent = indent
            continue
        if clipped and (not _PRIVATE_RECORD.match(line) or _PRIVATE_ENCODED_RECORD.fullmatch(line)):
            continue
        clipped = False
        if len(line.encode("utf-8")) > 4096:
            # Complete oversized non-secret line (e.g. bulky pytest Row dump): omit it without
            # poisoning later assertions, since all secret/trace checks already ran on the full line.
            continue
        kept.append(line.rstrip())
    return kept


def _utf8_line_bytes(line):
    """Return the UTF-8 byte length of a single line including its trailing newline."""
    return len(line.encode("utf-8")) + 1


def _truncate_utf8(text, max_bytes):
    """Truncate text to at most max_bytes UTF-8 bytes without splitting multibyte characters."""
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 3:
        return encoded[:max_bytes].decode("utf-8", "ignore")
    return encoded[:max_bytes - 3].decode("utf-8", "ignore") + "..."


def _safe_xml_bytes(path, root_dir, max_bytes=64 * 1024 * 1024):
    """Read a regular, non-symlink XML file strictly inside root_dir without following links."""
    try:
        if path.is_symlink():
            return None
        resolved_root = root_dir.resolve()
        resolved = path.resolve()
        resolved.relative_to(resolved_root)
        fd = os.open(resolved, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (OSError, ValueError):
        return None
    try:
        with os.fdopen(fd, "rb") as stream:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > max_bytes:
                return None
            data = stream.read(max_bytes + 1)
    except OSError:
        return None
    return data if len(data) <= max_bytes else None


def _compact_one_line(text, limit=180):
    """Collapse whitespace for a concise single-line failure summary."""
    cleaned = " ".join((text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[:limit - 3] + "..."


def _select_context_lines(text, *, max_lines, max_bytes, line_prefix=""):
    """Select diagnostic context lines prioritizing causes, assertions, and project frames under line and byte caps."""
    if isinstance(text, list):
        raw_lines = list(text)
    else:
        raw_lines = _strip_private_blocks((text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    while raw_lines and not raw_lines[0].strip():
        raw_lines.pop(0)
    while raw_lines and not raw_lines[-1].strip():
        raw_lines.pop()
    if not raw_lines or max_lines <= 0 or max_bytes <= 0:
        return []

    prefix_bytes = len(line_prefix.encode("utf-8"))
    trimmed = [_truncate_utf8(line, 450) for line in raw_lines]
    costs = [prefix_bytes + _utf8_line_bytes(line) for line in trimmed]

    def gap_line(skipped):
        return f"  (... {skipped} lines omitted ...)"

    def rendered_stats(indices):
        n_lines = len(indices)
        n_bytes = sum(costs[i] for i in indices)
        for a, b in zip(indices, indices[1:]):
            if b > a + 1:
                n_lines += 1
                n_bytes += prefix_bytes + _utf8_line_bytes(gap_line(b - a - 1))
        return n_lines, n_bytes

    if len(trimmed) <= max_lines and sum(costs) <= max_bytes:
        return trimmed

    def try_add(chosen, idx):
        if idx in chosen or not (0 <= idx < len(trimmed)):
            return False
        candidate = sorted(chosen | {idx})
        n_lines, n_bytes = rendered_stats(candidate)
        if n_lines <= max_lines and n_bytes <= max_bytes:
            chosen.add(idx)
            return True
        return False

    chosen = set()
    # Prioritize deepest causes (+ immediate frame), assertions, and project frames BEFORE bulky head/tail.
    causes = [i for i in range(len(trimmed) - 1, -1, -1) if _JUNIT_CAUSE_RE.search(trimmed[i])]
    asserts = [i for i in range(len(trimmed)) if _JUNIT_ASSERT_RE.search(trimmed[i])]
    project = [i for i in range(len(trimmed)) if _JUNIT_PROJECT_RE.search(trimmed[i])]
    priority = []
    for idx in causes:
        priority.append(idx)
        if idx + 1 < len(trimmed):
            priority.append(idx + 1)
    priority.extend(asserts)
    priority.extend(project)
    key_limit = max(2, max_lines // 2)
    added_keys = 0
    for idx in priority:
        if added_keys >= key_limit:
            break
        if try_add(chosen, idx):
            added_keys += 1
    if len(trimmed) > 1:
        try_add(chosen, len(trimmed) - 1)
    try_add(chosen, 0)
    head_i, tail_i = 1, len(trimmed) - 2
    while head_i <= tail_i:
        progressed = False
        if try_add(chosen, head_i):
            progressed = True
        head_i += 1
        if head_i <= tail_i and try_add(chosen, tail_i):
            progressed = True
        tail_i -= 1
        if not progressed:
            break
    if not chosen:
        avail = max_bytes - prefix_bytes - 1
        return [_truncate_utf8(trimmed[0], avail)] if avail > 0 else []
    selected = []
    prev = None
    for idx in sorted(chosen):
        if prev is not None and idx > prev + 1:
            selected.append(gap_line(idx - prev - 1))
        selected.append(trimmed[idx])
        prev = idx
    return selected


def _extract_junit_failures(reports, root_dir):
    """Extract failing/errored testcases and suite-level errors with context from JUnit XML reports."""
    failures = []
    seen_bytes = 0
    for path in reports:
        if seen_bytes >= _JUNIT_BUILD_DISCOVERY_MAX_BYTES:
            break
        remaining = _JUNIT_BUILD_DISCOVERY_MAX_BYTES - seen_bytes
        if remaining <= 0:
            break
        data = _safe_xml_bytes(path, root_dir, max_bytes=remaining)
        if data is None:
            continue
        seen_bytes += len(data)
        try:
            root = ET.fromstring(data)
        except (ET.ParseError, LookupError, ValueError):
            continue
        suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
        if not suites:
            suites = [root]
        for suite in suites:
            suite_name = (suite.get("name") or path.stem).strip()
            suite_stream_text = ""
            for tag in ("system-err", "system-out"):
                extra = suite.find(tag)
                if extra is not None and (extra.text or "").strip():
                    suite_stream_text = (extra.text or "").strip("\r\n")
                    break
            suite_stream_used = False
            suite_case_failures = 0
            for case in suite.iter("testcase"):
                prob = case.find("failure")
                kind = "failure"
                if prob is None:
                    prob = case.find("error")
                    kind = "error"
                if prob is None:
                    continue
                suite_case_failures += 1
                classname = (case.get("classname") or "").strip()
                name = (case.get("name") or "").strip()
                if classname and name:
                    ident = f"{classname}::{name}"
                else:
                    ident = classname or name or suite_name
                exc_type = (prob.get("type") or "").strip()
                message = (prob.get("message") or "").strip("\r\n") if (prob.get("message") or "").strip() else ""
                body = (prob.text or "").strip("\r\n") if (prob.text or "").strip() else ""
                if not body:
                    for tag in ("system-err", "system-out"):
                        extra = case.find(tag)
                        if extra is not None and (extra.text or "").strip():
                            body = (extra.text or "").strip("\r\n")
                            break
                if not message and not body and suite_stream_text and not suite_stream_used:
                    body = suite_stream_text
                    suite_stream_used = True
                failures.append((ident, kind, exc_type, message, body))
            try:
                suite_errors = int(suite.get("errors") or 0)
                reported = suite_errors + int(suite.get("failures") or 0)
            except ValueError:
                suite_errors = reported = 0
            if reported > suite_case_failures:
                prob = suite.find("error")
                if prob is not None:
                    kind = "suite error"
                else:
                    prob = suite.find("failure")
                    if prob is not None:
                        kind = "suite failure"
                    else:
                        kind = "suite error" if suite_errors > 0 else "suite failure"
                exc_type = (prob.get("type") or "").strip() if prob is not None else ""
                raw_msg = (prob.get("message") or "") if prob is not None else ""
                message = raw_msg.strip("\r\n") if raw_msg.strip() else ""
                raw_body = (prob.text or "") if prob is not None else ""
                body = raw_body.strip("\r\n") if raw_body.strip() else ""
                if not body and suite_stream_text:
                    body = suite_stream_text
                if not message and not body:
                    message = f"testsuite reported errors={suite.get('errors', '0')}, failures={suite.get('failures', '0')}"
                failures.append((suite_name, kind, exc_type, message, body))
    return failures


def _discover_build_junit_reports(source_root):
    """Best-effort, symlink-safe discovery of Scala unit-test JUnit XMLs under scala2.13."""
    project = source_root / "scala2.13"
    if project.is_symlink() or not project.is_dir():
        return []
    found = []

    def collect(surefire_dir):
        if surefire_dir.is_symlink() or not surefire_dir.is_dir():
            return
        for entry in sorted(surefire_dir.iterdir()):
            if len(found) >= _JUNIT_BUILD_DISCOVERY_MAX_FILES:
                return
            if entry.is_symlink():
                continue
            if entry.is_file() and entry.name.startswith("TEST-") and entry.name.endswith(".xml"):
                found.append(entry)
            elif entry.is_dir():
                for child in sorted(entry.iterdir()):
                    if len(found) >= _JUNIT_BUILD_DISCOVERY_MAX_FILES:
                        return
                    if (not child.is_symlink() and child.is_file()
                            and child.name.startswith("TEST-") and child.name.endswith(".xml")):
                        found.append(child)

    def scan_target(target_dir):
        if target_dir.is_symlink() or not target_dir.is_dir():
            return
        for child in sorted(target_dir.iterdir()):
            if len(found) >= _JUNIT_BUILD_DISCOVERY_MAX_FILES:
                return
            if child.is_symlink() or not child.is_dir():
                continue
            if child.name == "surefire-reports":
                collect(child)
            elif child.name.startswith("spark"):
                collect(child / "surefire-reports")

    scan_target(project / "tests" / "target")
    excluded = {"tests", "target", "thirdparty", "integration_tests"}
    for child in sorted(project.iterdir()):
        if len(found) >= _JUNIT_BUILD_DISCOVERY_MAX_FILES:
            break
        if child.name.startswith(".") or child.name in excluded or child.is_symlink() or not child.is_dir():
            continue
        candidates = [child]
        for nested in sorted(child.iterdir()):
            if nested.name.startswith(".") or nested.name in ("target", "src") or nested.is_symlink() or not nested.is_dir():
                continue
            candidates.append(nested)
        for mod in candidates:
            if len(found) >= _JUNIT_BUILD_DISCOVERY_MAX_FILES:
                break
            if not (mod / "pom.xml").is_symlink() and (mod / "pom.xml").is_file():
                scan_target(mod / "target")
    return found


def _format_junit_failure_summary(sections):
    """Render a bounded, human-readable JUnit failure summary with per-case context."""
    non_empty = [(label, items) for label, items in sections if items]
    if not non_empty:
        return ""
    total_failed = sum(len(items) for _, items in non_empty)
    title = non_empty[0][0] if len(non_empty) == 1 else "test passes"
    header = f"=== Databricks failure summary: {title} ({total_failed} failed) ==="
    footer = "=== End Databricks failure summary ==="
    lines = [header, "[JUnit] Failed cases:"]
    numbered = []
    for label, items in non_empty:
        prefix = f"[{label}] " if len(non_empty) > 1 else ""
        for ident, kind, exc_type, message, body in items:
            safe_type = " ".join(_strip_private_blocks((exc_type or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")))
            safe_msg = _strip_private_blocks((message or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"))
            safe_body = _strip_private_blocks((body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"))
            numbered.append((prefix, ident, kind, safe_type, safe_msg, safe_body))
    index_used = sum(_utf8_line_bytes(line) for line in lines)
    omitted_reserve = _utf8_line_bytes(f"[JUnit]   ... and {total_failed} more failed cases omitted")
    listed = 0
    for idx, (prefix, ident, kind, safe_type, safe_msg, safe_body) in enumerate(numbered[:_JUNIT_FAILURE_MAX_INDEX], 1):
        short_id = _compact_one_line(ident, 200)
        short_type = _compact_one_line(safe_type, 100)
        first_msg = next((line for line in safe_msg if line.strip()), "")
        first_body = next((line for line in safe_body if line.strip()), "")
        brief = _compact_one_line(first_msg or first_body, 140)
        if short_type and short_type not in brief:
            brief = f"{short_type}: {brief}" if brief else short_type
        suffix = f" - {brief}" if brief else ""
        entry = f"[JUnit]   {idx}. {prefix}{short_id} [{kind}]{suffix}"
        entry_bytes = _utf8_line_bytes(entry)
        more_left = idx < len(numbered)
        if listed > 0 and index_used + entry_bytes + (omitted_reserve if more_left else 0) > _JUNIT_FAILURE_INDEX_BYTES:
            break
        lines.append(entry)
        index_used += entry_bytes
        listed += 1
    if listed < len(numbered):
        lines.append(f"[JUnit]   ... and {len(numbered) - listed} more failed cases omitted")
    lines.append("")
    lines.append("[JUnit] Failure details (with context):")

    omit_details_reserve = _utf8_line_bytes(f"[JUnit] (... details omitted for remaining {total_failed} failed cases ...)")
    used_bytes = sum(_utf8_line_bytes(line) for line in lines) + _utf8_line_bytes(footer) + omit_details_reserve
    avail_bytes = max(0, _JUNIT_FAILURE_SUMMARY_BYTES - used_bytes)
    detail_items = numbered[:_JUNIT_FAILURE_MAX_INDEX]
    count = max(1, len(detail_items))
    per_case_lines = max(8, min(_JUNIT_FAILURE_MAX_CASE_LINES, _JUNIT_FAILURE_MAX_DETAIL_LINES // count))
    per_case_bytes = max(384, min(_JUNIT_FAILURE_MAX_CASE_BYTES, avail_bytes // count))
    rendered = 0
    for idx, (prefix, ident, kind, safe_type, safe_msg, safe_body) in enumerate(detail_items, 1):
        block = [
            f"=== Failure [{idx}/{total_failed}] ===",
            f"Case: {prefix}{_compact_one_line(ident, 320)} [{kind}]",
        ]
        if safe_type:
            block.append(f"Type: {_compact_one_line(safe_type, 200)}")
        header_bytes = sum(_utf8_line_bytes(line) for line in block) + 1
        msg_budget = max(128, min(1024, (per_case_bytes - header_bytes) // 3))
        if safe_msg:
            for i, mline in enumerate(
                _select_context_lines(safe_msg, max_lines=4, max_bytes=msg_budget, line_prefix="Message: ")
            ):
                block.append(f"Message: {mline}" if i == 0 else f"  {mline}")
        body_lines_in = safe_body
        if body_lines_in and safe_msg and "\n".join(body_lines_in).strip() == "\n".join(safe_msg).strip():
            body_lines_in = []
        header_bytes = sum(_utf8_line_bytes(line) for line in block) + 1
        if body_lines_in:
            body_lines = max(4, per_case_lines - len(block))
            body_bytes = max(128, per_case_bytes - header_bytes)
            for cline in _select_context_lines(body_lines_in, max_lines=body_lines, max_bytes=body_bytes, line_prefix="  "):
                block.append(f"  {cline}")
        block.append("")
        block_bytes = sum(_utf8_line_bytes(line) for line in block)
        if block_bytes > avail_bytes:
            if rendered == 0 and avail_bytes > 128:
                trimmed = []
                for line in block:
                    n = _utf8_line_bytes(line)
                    if n > avail_bytes:
                        break
                    trimmed.append(line)
                    avail_bytes -= n
                lines.extend(trimmed)
                rendered += 1
            remaining = len(numbered) - rendered
            if remaining > 0:
                lines.append(f"[JUnit] (... details omitted for remaining {remaining} failed cases ...)")
            break
        lines.extend(block)
        avail_bytes -= block_bytes
        rendered += 1
    else:
        if len(numbered) > rendered:
            lines.append(f"[JUnit] (... details omitted for remaining {len(numbered) - rendered} failed cases ...)")
    lines.append(footer)
    return "\n".join(lines) + "\n"


def _write_optional_text(destination, text, cap=_JUNIT_FAILURE_SUMMARY_BYTES):
    """Atomically write bounded best-effort UTF-8 diagnostics without following symlinks."""
    if not text:
        return
    data = text.encode("utf-8")
    if len(data) > cap:
        data = data[:cap].rpartition(b"\n")[0] + b"\n"
    tmp = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(data)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        os.replace(tmp, destination)
    except OSError:
        pass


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
    executed = False
    failed_junit_sections = []
    active_junit_pass = None
    reports = SOURCE / "scala2.13/integration_tests/target"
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
        executed = True
        if phase == "test":
            active_junit_pass = (f"pytest ({mode})" if targets is None else f"pytest targeted ({mode})", frozenset())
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
                if failed_command or counts[2]:
                    failed_junit_sections.append((active_junit_pass[0], sorted(reports.glob("run_dir*/TEST-pytest-*.xml"))))
                active_junit_pass = None
                if empty_report and not failed_command:
                    detail = "pytest report had no executed cases"
                if empty_report or counts[0] <= counts[1] or counts[2]:
                    raise ValueError("Missing or failed product tests")
                stage = phase if failed_command else "readiness"
                ready = verify_readiness(["databricks", "upstream"] if mode == "CI_PART1" else ["databricks"])
            else:
                counts, empty_xml, missing, skipped_only = junit_targeted(reports, targets, test_root)
                if failed_command or counts[2]:
                    failed_junit_sections.append((active_junit_pass[0], sorted(reports.glob("run_dir*/TEST-pytest-*.xml"))))
                active_junit_pass = None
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
                                pass_prior = frozenset(prior_xmls)
                                active_junit_pass = (f"pytest fallback ({fb_mode})", pass_prior)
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
                                fb_counts, fb_empty = junit(reports, exclude=pass_prior)
                                pass_xmls = sorted(p for p in reports.glob("run_dir*/TEST-pytest-*.xml") if p not in pass_prior)
                                if failed_command or fb_counts[2]:
                                    failed_junit_sections.append((active_junit_pass[0], pass_xmls))
                                active_junit_pass = None
                                prior_xmls |= set(pass_xmls)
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
    except (OSError, ValueError, ET.ParseError, LookupError) as exc:
        rc = rc or 1
        if detail is None:
            detail = f"errno {exc.errno}" if isinstance(exc, OSError) and exc.errno is not None else "invalid evidence"
    if rc and executed:
        try:
            sections = []
            if phase == "test":
                if not failed_junit_sections and active_junit_pass is not None:
                    label, excluded = active_junit_pass
                    failed_junit_sections.append((label, sorted(
                        p for p in reports.glob("run_dir*/TEST-pytest-*.xml") if p not in excluded
                    )))
                for label, xmls in failed_junit_sections:
                    items = _extract_junit_failures(xmls, reports)
                    if items:
                        sections.append((label, items))
            else:
                items = _extract_junit_failures(_discover_build_junit_reports(SOURCE), SOURCE)
                if items:
                    sections.append(("Scala unit tests", items))
            summary = _format_junit_failure_summary(sections)
            if summary:
                _write_optional_text(work / "junit_failures.txt", summary)
        except (OSError, ValueError, ET.ParseError, LookupError):
            pass  # Best-effort diagnostics must never mask the phase exit or receipt.
    result = {"ok": rc == 0, "exit": rc, "stage": stage, "junit": counts, "ready": ready, "detail": detail}
    if unit_tests:
        result["unit_junit"] = unit_counts
    if targeted_skipped_ok:
        result["targeted_skipped_ok"] = True
    return result
