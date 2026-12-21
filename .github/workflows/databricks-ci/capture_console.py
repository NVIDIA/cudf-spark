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

    def _add_diag(self, line):
        """Append one complete line to the diagnostics window."""
        self.diagnostics.add(line + b"\n")

    def feed(self, data):
        """Append a chunk and collect complete diagnostic lines across chunk boundaries."""
        self.log.add(data)
        lines = (self.pending + data).split(b"\n")
        self.pending = lines.pop()
        for line in lines:
            if not self.discard:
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
