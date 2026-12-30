# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[2] / "workflows/cache-source.py"
resolve = runpy.run_path(str(SOURCE))["resolve"]
MAIN_SHA = "a" * 40
RELEASE_SHA = "b" * 40
RELEASE = "release/00.12"


class CacheSourceTest(unittest.TestCase):
    def test_main_uses_event_commit_without_lookup(self):
        lookup = Mock()
        for source in ("", "main"):
            with self.subTest(source=source):
                self.assertEqual(resolve(source, MAIN_SHA, lookup), ("main", MAIN_SHA))
        lookup.assert_not_called()

    def test_release_uses_protected_branch_commit(self):
        lookup = Mock(return_value={"name": RELEASE, "protected": True, "commit": {"sha": RELEASE_SHA}})
        self.assertEqual(resolve(RELEASE, MAIN_SHA, lookup), (RELEASE, RELEASE_SHA))
        lookup.assert_called_once_with(RELEASE)

    def test_invalid_sources_never_reach_lookup(self):
        for source in ("pull-request/1", "refs/tags/v1", RELEASE_SHA, "release/1.12",
                       "release/00.1", "release/00x12", RELEASE + "-rc", "refs/heads/" + RELEASE):
            with self.subTest(source=source):
                lookup = Mock()
                with self.assertRaises(ValueError):
                    resolve(source, MAIN_SHA, lookup)
                lookup.assert_not_called()

    def test_release_requires_matching_name_and_explicit_protection(self):
        record = {"name": RELEASE, "protected": True, "commit": {"sha": RELEASE_SHA}}
        for override in ({"name": RELEASE + "-rc"}, {"protected": False}, {"protected": "true"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                resolve(RELEASE, MAIN_SHA, Mock(return_value={**record, **override}))

    def test_both_sources_require_a_full_lowercase_commit(self):
        for sha in (MAIN_SHA[:12], MAIN_SHA.upper(), "z" * 40, None):
            with self.subTest(source="main", sha=sha), self.assertRaises(ValueError):
                resolve("main", sha, self.fail)
            lookup = Mock(return_value={"name": RELEASE, "protected": True, "commit": {"sha": sha}})
            with self.subTest(source=RELEASE, sha=sha), self.assertRaises(ValueError):
                resolve(RELEASE, MAIN_SHA, lookup)

    def test_release_lookup_error_cannot_fall_back_to_main(self):
        lookup = Mock(side_effect=OSError("branch lookup unavailable"))
        with self.assertRaises(OSError):
            resolve(RELEASE, MAIN_SHA, lookup)
        lookup.assert_called_once_with(RELEASE)
