# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable driver: run one phase and retain bounded local streams, without live output."""

import base64
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import time


_PYTEST_SECTION = re.compile(rb"=+\s+(?:FAILURES|ERRORS)\s+=+")
_PYTEST_SUMMARY = re.compile(rb"=+\s+short test summary info\s+=+")
_PYTEST_DONE = re.compile(rb"=+\s+(?:\d+\s+[a-z]+,\s*)*\d+\s+(?:failed|error|errors|passed|skipped)\b.*=+")
_WAVE_WORKER = re.compile(rb"^(\[wave-\d+-worker-\d+\])\s+")
_WAVE_BOUNDARY = re.compile(rb"^(?:START|PASS)\s+")
_FAILURE_TRIGGER = re.compile(
    rb"(?:\*\*\* (?:FAILED|ABORTED|RUN ABORTED) \*\*\*|Parallel unit tests failed:|"
    rb"failed to capture a thread dump:|"
    rb"^(?:wave-\d+\s+worker-\d+:|Exception in thread |ERROR collecting |"
    rb"FATAL ERROR in native method|# A fatal error has been detected)|OutOfMemoryError)"
)
_THREAD_DUMP = b"thread dump of the hung test JVM"
_MAVEN_RULE = b"[INFO] ------------------------------------------------------------------------"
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
_PRIVATE_ARMOR = re.compile(rb"-----(BEGIN|END) [A-Z0-9 ]+-----")
_PRIVATE_RECORD = re.compile(
    rb"^(?:\[(?:INFO|WARN(?:ING)?|ERROR|DEBUG|FATAL|JUnit|driver|GPU)\b|"
    rb"\d{2,4}[-/]\d\d[-/]\d\d[ T]|=== |Traceback \(|(?:FAIL|ERROR): |"
    rb"={5,}\s+(?:FAILURES|ERRORS|short test summary info|"
    rb"(?:\d+\s+[a-z]+,\s*)*\d+\s+(?:failed|error|errors|passed|skipped)"
    rb"(?:,\s*\d+\s+[a-z]+)*\s+in\s+[0-9.]+s(?:\s+\([0-9:]+\))?)\s+={5,}\s*$)"
)
_PRIVATE_HEREDOC = re.compile(r"<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?")
_PRIVATE_XML = re.compile(r"<(/?)(password|passphrase|privateKey|secret|token)>", re.I)
_PRIVATE_TRACE = re.compile(r"^\s*(?:\[[A-Z]+\]\s*)?(?:\++\s|\$\s|>>>\s|(?:Environment|Environment variables):\s*$)")
_PRIVATE_ENCODED_RECORD = re.compile(rb"\[[A-Z]+\]\s+[A-Za-z0-9_+/=-]+\s*")
_PRIVATE_TRUNCATED = re.compile(rb"\[\.\.\. \d+ bytes omitted \.\.\.\]")


class Window:
    def __init__(self, head, tail):
        """Set the byte limits for the retained beginning and end of a stream."""
        self.head_limit, self.tail_limit = head, tail
        self.head, self.tail = bytearray(), bytearray()
        self.size = 0

    def add(self, data):
        """Keep the first and last bytes within their limits while counting the entire stream."""
        self.size += len(data)
        split = min(self.head_limit - len(self.head), len(data))
        self.head.extend(data[:split])
        self.tail.extend(data[max(split, len(data) - self.tail_limit):])
        del self.tail[:max(0, len(self.tail) - self.tail_limit)]

    def value(self):
        """Return the retained output with an omission marker if bytes were dropped."""
        lost = self.size - len(self.head) - len(self.tail)
        if not lost:
            return bytes(self.head + self.tail)
        first = self.head.rpartition(b"\n")[0]
        last = self.tail.partition(b"\n")[2]
        return bytes(first + f"\n[... {self.size - len(first) - len(last)} bytes omitted ...]\n".encode() + last)


class Stream:
    def __init__(self):
        """Set up separate buffers for the log tail and diagnostic excerpts."""
        self.log = Window(0, 128 * 1024)
        self.diagnostics = Window(16 * 1024, 16 * 1024)
        self.pending = b""
        self.discard = False
        self.end = None
        self.worker_context = {}
        self.global_context = 0
        self.armor = False
        self.until = None
        self.private_indent = None
        self.secret_clipped = False

    def _add_diag(self, line):
        """Append one complete line to the diagnostics window."""
        self.diagnostics.add(line + b"\n")

    def _is_private(self, raw):
        """Track multiline secret boundaries so excerpting never detaches a secret continuation."""
        markers = _PRIVATE_ARMOR.findall(raw)
        if markers:
            for marker in markers:
                if marker == b"END" and not self.armor:
                    self.diagnostics = Window(16 * 1024, 16 * 1024)
                    self.worker_context.clear()
                    self.global_context = 0
                self.armor = marker == b"BEGIN"
            self.secret_clipped = False
            return True
        if self.armor:
            return True
        if len(raw) > 4096 or _PRIVATE_TRUNCATED.fullmatch(raw):
            self.secret_clipped = True
            return True
        try:
            line = raw.removesuffix(b"\r").decode("utf-8")
        except UnicodeDecodeError:
            return True
        if self.until is not None:
            if self.until.fullmatch(line.strip()):
                self.until = None
            return True
        indent = len(line) - len(line.lstrip())
        if self.private_indent is not None:
            if not line.strip() or indent > self.private_indent:
                return True
            self.private_indent = None
        xml = _PRIVATE_XML.search(line)
        if xml and xml[1] == "/":
            self.diagnostics = Window(16 * 1024, 16 * 1024)
            self.worker_context.clear()
            self.global_context = 0
            self.secret_clipped = False
            return True
        trace = _PRIVATE_TRACE.search(line)
        if trace or _PRIVATE_SECRET.search(line) or _PRIVATE_COMMAND.search(line):
            if trace or line.rstrip().endswith((":", "=")):
                self.secret_clipped = True
            heredoc = _PRIVATE_HEREDOC.search(line)
            if heredoc:
                self.until = re.compile(re.escape(heredoc[1]))
            elif xml and "</" + xml[2].lower() + ">" not in line.lower():
                self.until = re.compile(r".*</" + re.escape(xml[2]) + r">.*", re.I)
            elif line.count("'") % 2 or line.count('"') % 2:
                quote = "'" if line.count("'") % 2 else '"'
                self.until = re.compile(r".*" + quote + r"[,;)]?")
            elif re.search(r"[:=]\s*[|>][+-]?\s*$", line) or re.match(
                    r"\s*(?:proxy-authorization|authorization|cookie|set-cookie)\s*:", line, re.I):
                self.private_indent = indent
            return True
        if self.secret_clipped and (not _PRIVATE_RECORD.match(raw) or _PRIVATE_ENCODED_RECORD.fullmatch(raw)):
            return True
        self.secret_clipped = False
        return False

    def feed(self, data):
        """Append a chunk and collect complete diagnostic lines across chunk boundaries."""
        self.log.add(data)
        lines = (self.pending + data).split(b"\n")
        self.pending = lines.pop()
        for line in lines:
            if self.discard:
                self.secret_clipped = True
            elif not self._is_private(line):
                tag = re.sub(rb"\x1b\[[0-9;:]*m", b"", line).strip()
                worker_match = _WAVE_WORKER.match(tag)
                worker = worker_match.group(1) if worker_match else None
                body_tag = tag[worker_match.end():] if worker_match else tag
                added = False
                if tag.startswith(b"=== Databricks failure summary:"):
                    self.end = b"=== End Databricks failure summary ==="
                    self.worker_context.clear()
                    self.global_context = 0
                elif self.end is None and tag == b"=== Databricks GPU diagnostics ===":
                    self.end = b"=== End Databricks GPU diagnostics ==="
                    self.worker_context.clear()
                    self.global_context = 0
                elif self.end is None and _PYTEST_SECTION.fullmatch(tag):
                    self.end = b"pytest"
                    self.worker_context.clear()
                    self.global_context = 0
                elif self.end is None and _PYTEST_SUMMARY.fullmatch(tag):
                    self.end = b"pytest-summary"
                    self.worker_context.clear()
                    self.global_context = 0
                elif tag.startswith(b"----- First Spark failure records:"):
                    self.end = b"end-of-stream"
                    self.worker_context.clear()
                    self.global_context = 0
                elif self.end == b"pytest" and _PYTEST_SUMMARY.fullmatch(tag):
                    self.end = b"pytest-summary"
                elif self.end == b"pytest-summary" and tag.startswith(b"+ "):
                    self.end = None

                if self.end is not None:
                    self._add_diag(line)
                    added = True
                    if tag == self.end or (self.end in (b"pytest", b"pytest-summary") and _PYTEST_DONE.fullmatch(tag)):
                        self.end = None
                elif _THREAD_DUMP in body_tag or _FAILURE_TRIGGER.search(body_tag):
                    self._add_diag(line)
                    added = True
                    if _THREAD_DUMP in body_tag:
                        # ParallelUnitTestRunner prefixes only the header; jstack output itself is unprefixed.
                        self.global_context = max(self.global_context, 40)
                    elif worker is not None:
                        if worker not in self.worker_context and len(self.worker_context) >= 16:
                            self.worker_context.pop(next(iter(self.worker_context)))
                        self.worker_context[worker] = max(self.worker_context.get(worker, 0), 20)
                    else:
                        self.global_context = max(self.global_context, 20)
                elif worker is not None and worker in self.worker_context:
                    if _WAVE_BOUNDARY.match(body_tag):
                        self.worker_context.pop(worker, None)
                    else:
                        self._add_diag(line)
                        added = True
                        left = self.worker_context[worker] - 1
                        if left <= 0:
                            self.worker_context.pop(worker, None)
                        else:
                            self.worker_context[worker] = left
                elif worker is None and self.global_context > 0:
                    if tag.startswith(b"+ ") or tag == _MAVEN_RULE:
                        self.global_context = 0
                    else:
                        self._add_diag(line)
                        added = True
                        self.global_context -= 1
                if not added and body_tag.startswith((b"[ERROR]", b"Caused by:")):
                    self._add_diag(line)
            self.discard = False
        if len(self.pending) > 65536 or self.discard:
            self.pending = b""
            self.discard = True


def capture(destination, command):
    """Capture bounded stdout and stderr evidence and return the command's exit status."""
    streams = [Stream(), Stream()]
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as proc, selectors.DefaultSelector() as ready:
        for pipe, stream in zip((proc.stdout, proc.stderr), streams):
            ready.register(pipe, selectors.EVENT_READ, stream)
        drain_until = None
        while ready.get_map():
            for key, _ in ready.select(0.25):
                data = os.read(key.fd, 65536)
                if data:
                    key.data.feed(data)
                else:
                    if key.data.pending:
                        key.data.feed(b"\n")
                    ready.unregister(key.fileobj)
            # The test supervisor cleans up descendants. An inherited pipe must not hold
            # the wrapper open after the actual phase has already returned.
            if proc.poll() is not None:
                drain_until = drain_until or time.monotonic() + 2
                if time.monotonic() >= drain_until:
                    break
        rc = proc.wait()
    try:
        chunks = [s.log.value() for s in streams] + [s.diagnostics.value() for s in streams]
        destination.write_text(json.dumps([base64.b64encode(c).decode("ascii") for c in chunks]), encoding="ascii")
    except OSError:
        pass  # Missing optional evidence does not change the command's result.
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(capture(Path(sys.argv[1]), sys.argv[2:]))
