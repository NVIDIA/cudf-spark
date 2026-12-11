# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import archive


class SparkArchiveTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.path = self.root / "cache" / "fixture.tgz"
        self.url = "https://example.invalid/fixture.tgz"
        self.content = b"test archive bytes"
        self.digest = hashlib.sha512(self.content).hexdigest()

    def test_verified_download_then_hit_without_network(self):
        fetch = Mock(side_effect=lambda _, file: file.write_bytes(self.content))
        archive.ensure(self.path, self.url, self.digest, fetch)
        archive.ensure(self.path, self.url, self.digest, fetch)
        self.assertEqual(self.path.read_bytes(), self.content)
        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(fetch.call_args.args[0], self.url)

    @patch("archive.subprocess.run")
    def test_cold_download_has_time_for_a_slow_retry(self, run):
        archive.download(self.url, self.path)
        command = run.call_args.args[0]
        attempt = int(command[command.index("--max-time") + 1])
        retries = int(command[command.index("--retry-max-time") + 1])
        self.assertGreaterEqual(attempt, 60 * 60)
        self.assertGreater(retries, attempt)
        self.assertGreater(run.call_args.kwargs["timeout"], retries + attempt)

    def test_corrupt_restore_and_invalid_download_are_not_reused(self):
        self.path.parent.mkdir()
        self.path.write_bytes(b"bad restored archive")
        with self.assertRaisesRegex(ValueError, "expected SHA-512"):
            archive.ensure(self.path, self.url, self.digest, lambda _, file: file.write_bytes(b"bad download"))
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), b"bad restored archive")

        def refetch(url, file):
            self.assertEqual(self.path.read_bytes(), b"bad restored archive")
            file.write_bytes(self.content)

        archive.ensure(self.path, self.url, self.digest, refetch)
        self.assertEqual(self.path.read_bytes(), self.content)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_ancestor_symlink_is_rejected_before_restore_and_use(self):
        home = self.root / "home"
        cache = home / ".cache" / "cudf-spark" / "spark"
        cache.parent.mkdir(parents=True)
        outside = self.root / "outside"
        outside.mkdir()
        name, _, _ = archive.archive("2.12")
        external_file = outside / name
        external_file.write_bytes(b"must not change")

        def invoke(operation):
            return subprocess.run(
                [sys.executable, "-B", archive.__file__, operation, "2.12"],
                env={**os.environ, "HOME": str(home), "PATH": ""},
                capture_output=True, text=True,
            )

        metadata = invoke("metadata")
        self.assertEqual(metadata.returncode, 0, metadata.stderr)
        self.assertIn(f"path={cache / name}\n", metadata.stdout)
        cache.symlink_to(outside, target_is_directory=True)
        for operation in ("metadata", "ensure"):
            with self.subTest(operation=operation):
                result = invoke(operation)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("Refusing symlink", result.stderr)
                self.assertEqual(external_file.read_bytes(), b"must not change")

    def test_leaf_symlink_is_never_used_even_if_digest_matches(self):
        self.path.parent.mkdir()
        outside = self.root / "verified-bytes"
        outside.write_bytes(self.content)
        self.path.symlink_to(outside)
        fetch = Mock()
        with self.assertRaisesRegex(ValueError, "Refusing symlink"):
            archive.ensure(self.path, self.url, self.digest, fetch)
        fetch.assert_not_called()
        self.assertTrue(self.path.is_symlink())
        self.assertEqual(outside.read_bytes(), self.content)

    def test_failed_download_leaves_no_partial_archive(self):
        def fail(url, file):
            file.write_bytes(b"partial")
            raise subprocess.TimeoutExpired("curl", 600)

        with self.assertRaises(subprocess.TimeoutExpired):
            archive.ensure(self.path, self.url, self.digest, fail)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_lane_metadata_addresses_distinct_public_archives(self):
        entries = [archive.archive(scala) for scala in ("2.12", "2.13")]
        self.assertNotEqual(entries[0][0], entries[1][0])
        for name, url, digest in entries:
            self.assertTrue(url.startswith("https://archive.apache.org/dist/spark/spark-"))
            self.assertTrue(url.endswith("/" + name))
            self.assertRegex(digest, r"^[0-9a-f]{128}$")

    def test_additional_spark_release_resolution_and_cli(self):
        self.assertEqual(archive.additional_versions("2.12"), ["3.4.0"])
        self.assertEqual(archive.additional_versions("2.13"), [])

        default_212 = archive.archive("2.12")
        explicit_primary = archive.archive("2.12", "3.3.0")
        extra_212 = archive.archive("2.12", "3.4.0")
        self.assertEqual(default_212, explicit_primary)
        self.assertEqual(default_212[0], "spark-3.3.0-bin-hadoop3.tgz")
        self.assertEqual(extra_212[0], "spark-3.4.0-bin-hadoop3.tgz")
        self.assertEqual(extra_212[1], "https://archive.apache.org/dist/spark/spark-3.4.0/spark-3.4.0-bin-hadoop3.tgz")
        self.assertRegex(extra_212[2], r"^[0-9a-f]{128}$")

        with self.assertRaisesRegex(ValueError, "Unknown Spark release"):
            archive.archive("2.12", "3.5.0")
        with self.assertRaisesRegex(ValueError, "Unknown Spark release"):
            archive.archive("2.13", "3.4.0")
        with self.assertRaisesRegex(ValueError, "Invalid Spark release"):
            archive.archive("2.12", "3.4")

        home = self.root / "home"
        home.mkdir()
        env = {**os.environ, "HOME": str(home), "PATH": ""}

        add_212 = subprocess.run(
            [sys.executable, "-B", archive.__file__, "additional", "2.12"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(add_212.stdout, "3.4.0\n")

        add_213 = subprocess.run(
            [sys.executable, "-B", archive.__file__, "additional", "2.13"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertEqual(add_213.stdout, "")

        meta_340 = subprocess.run(
            [sys.executable, "-B", archive.__file__, "metadata", "2.12", "--version", "3.4.0"],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertIn("name=spark-3.4.0-bin-hadoop3.tgz\n", meta_340.stdout)
        self.assertIn(f"key=spark-archive-v1-spark-3.4.0-bin-hadoop3.tgz-{extra_212[2]}\n", meta_340.stdout)

        bad_cli = subprocess.run(
            [sys.executable, "-B", archive.__file__, "metadata", "2.12", "--version", "9.9.9"],
            env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(bad_cli.returncode, 0)
        self.assertIn("Unknown Spark release 9.9.9", bad_cli.stderr)

        bad_add = subprocess.run(
            [sys.executable, "-B", archive.__file__, "additional", "2.12", "--version", "3.4.0"],
            env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(bad_add.returncode, 0)

    def test_invalid_or_duplicate_additional_releases_rejected(self):
        good_digest = "a" * 128
        cases = [
            ("non-list additional", {"2.12": {"version": "3.3.0", "sha512": good_digest, "additional": "3.4.0"}},
             "Invalid additional Spark releases"),
            ("duplicate of primary", {"2.12": {"version": "3.3.0", "sha512": good_digest,
                                               "additional": [{"version": "3.3.0", "sha512": good_digest}]}},
             "Duplicate Spark release 3.3.0"),
            ("duplicate within additional", {"2.12": {"version": "3.3.0", "sha512": good_digest,
                                                      "additional": [{"version": "3.4.0", "sha512": good_digest},
                                                                     {"version": "3.4.0", "sha512": good_digest}]}},
             "Duplicate Spark release 3.4.0"),
            ("bad additional sha512", {"2.12": {"version": "3.3.0", "sha512": good_digest,
                                                "additional": [{"version": "3.4.0", "sha512": "not-hex"}]}},
             "Invalid Spark release or SHA-512"),
            ("bad additional version", {"2.12": {"version": "3.3.0", "sha512": good_digest,
                                                 "additional": [{"version": "3.4", "sha512": good_digest}]}},
             "Invalid Spark release or SHA-512"),
        ]
        for label, payload, pattern in cases:
            with self.subTest(label), patch.object(Path, "read_text", return_value=json.dumps(payload)):
                with self.assertRaisesRegex(ValueError, pattern):
                    archive.archive("2.12")
