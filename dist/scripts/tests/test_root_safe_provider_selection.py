# Copyright (c) 2026, NVIDIA CORPORATION.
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

import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile


DIST_DIR = Path(__file__).resolve().parents[2]
STANDARD_ASSEMBLER = DIST_DIR / "build" / "package-parallel-worlds.py"
FAST_ASSEMBLER = DIST_DIR / "scripts" / "build-unshim-parallel-world.py"
BINARY_DEDUPE = DIST_DIR / "scripts" / "binary-dedupe.sh"

SHARED = "org/apache/iceberg/Shared.class"
NEWER_ONLY = "org/apache/iceberg/NewerOnly.class"
OLDER_ONLY = "org/apache/iceberg/OlderOnly.class"
NEWER_IMPL = "org/apache/iceberg/NewerImpl.class"
OLDER_IMPL = "org/apache/iceberg/OlderImpl.class"
PRIVATE_BUILD_INFO = "cudf-spark-private-version-info.properties"
BUILD_INFO_EVENT = "com/nvidia/spark/rapids/SparkRapidsBuildInfoEvent.class"


def write_jar(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as jar:
        for name, contents in entries.items():
            jar.writestr(name, contents)


def artifact_path(base_dir, artifact, buildver):
    artifact_id = "cudf-spark-%s_2.13" % artifact
    return (base_dir / artifact / "target" / ("spark%s" % buildver) /
            ("%s-1.0-spark%s.jar" % (artifact_id, buildver)))


def create_artifacts(base_dir, older="353", newer="413"):
    for buildver in (older, newer):
        write_jar(artifact_path(base_dir, "sql-plugin-api", buildver), {
            BUILD_INFO_EVENT: b"runtime-independent-build-info-event",
        })

    write_jar(artifact_path(base_dir, "iceberg-common", newer), {
        SHARED: ("module-shared-" + newer).encode(),
        NEWER_ONLY: b"module-newer-only",
    })
    write_jar(artifact_path(base_dir, "aggregator", newer), {
        SHARED: ("aggregator-shared-" + newer).encode(),
        NEWER_ONLY: b"aggregator-newer-only",
        NEWER_IMPL: b"aggregator-newer-impl",
        PRIVATE_BUILD_INFO: b"version=1.0\nrevision=abc123\ndate=newer\n",
    })
    write_jar(artifact_path(base_dir, "iceberg-common", older), {
        SHARED: ("module-shared-" + older).encode(),
        OLDER_ONLY: b"module-older-only",
    })
    write_jar(artifact_path(base_dir, "aggregator", older), {
        SHARED: ("aggregator-shared-" + older).encode(),
        OLDER_ONLY: b"aggregator-older-only",
        OLDER_IMPL: b"aggregator-older-impl",
        PRIVATE_BUILD_INFO: b"version=1.0\nrevision=abc123\ndate=older\n",
    })


def read_bytes(root, entry):
    return (root / entry).read_bytes()


class FakeAttributes:
    def get(self, name):
        if name == "artifact_csv":
            return "sql-plugin-api,aggregator"
        raise KeyError(name)


class FakeProject:
    def __init__(self, source_dir, project_dir, target_dir, repository_dir,
                 buildvers="353,413", conventional=False):
        self.properties = {
            "included_buildvers": buildvers,
            "spark.rapids.source.basedir": str(source_dir),
            "spark.rapids.project.basedir": str(project_dir),
            "project.version": "1.0",
            "scala.binary.version": "2.13",
            "project.build.directory": str(target_dir),
            "env.ART_URL": "",
            "maven.local.repository": str(repository_dir),
            "should.build.conventional.jar": conventional,
            "spark353.version": "3.5.3",
            "spark413.version": "4.1.3",
            "spark359.version": "3.5.9",
            "spark3510.version": "3.5.10",
            "spark400.version": "4.0.0",
        }

    def getProperty(self, name):
        return self.properties.get(name)


def execfile_compat(path, globals_dict):
    with open(path, "rb") as source:
        code = compile(source.read(), str(path), "exec")
    exec(code, globals_dict)


def load_fast_assembler():
    spec = importlib.util.spec_from_file_location("build_unshim_parallel_world", FAST_ASSEMBLER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RootSafeProviderSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.project_dir = self.root / "project"
        self.source_dir = self.root / "source"
        self.config_dir = self.source_dir / "dist"
        self.config_dir.mkdir(parents=True)
        (self.config_dir / "build").mkdir()
        (self.config_dir / "unshimmed-common-from-single-shim.txt").write_text("")
        (self.config_dir / "unshimmed-from-each-spark3xx.txt").write_text("")
        (self.config_dir / "root-safe-module-classes.txt").write_text("iceberg-common\n")
        (self.config_dir / "keep-in-spark-shared.txt").write_text("")
        (self.config_dir / "keep-in-spark-shim-dirs.txt").write_text(
            "org/apache/iceberg/*.class\n")
        (self.config_dir / "build" / "iceberg_runtime.py").write_text(
            "def system_runtime_path(get_property):\n"
            "    return None\n"
            "\n"
            "def coordinates(zip_handle, buildver, scala_version, get_property):\n"
            "    return []\n")
        (self.config_dir / "build" / "build_info.py").write_text(
            (DIST_DIR / "build" / "build_info.py").read_text())
        (self.config_dir / "build" / "buildver.py").write_text(
            (DIST_DIR / "build" / "buildver.py").read_text())
        (self.config_dir / "build" / "runtime_jar_entries.py").write_text(
            (DIST_DIR / "build" / "runtime_jar_entries.py").read_text())
        create_artifacts(self.project_dir)
        spark_repo = self.root / "repository" / "org" / "apache" / "spark"
        for buildver, version in (("353", "3.5.3"), ("413", "4.1.3"),
                                 ("359", "3.5.9"), ("3510", "3.5.10"), ("400", "4.0.0")):
            for module in ("spark-core", "spark-catalyst", "spark-sql", "spark-hive",
                           "spark-avro", "spark-unsafe", "spark-network-common",
                           "spark-network-shuffle", "spark-protobuf", "spark-sql-api",
                           "spark-common-utils"):
                artifact = "%s_2.13" % module
                write_jar(spark_repo / artifact / version /
                          ("%s-%s.jar" % (artifact, version)), {})
            other_scala = "spark-sql_2.12"
            write_jar(spark_repo / other_scala / version /
                      ("%s-%s.jar" % (other_scala, version)), {})

    def tearDown(self):
        self.temp_dir.cleanup()

    def assemble_standard(self, buildvers="353,413", conventional=False,
                          target_name="standard-target"):
        target_dir = self.root / target_name
        (target_dir / "deps").mkdir(parents=True)
        globals_dict = {
            "attributes": FakeAttributes(),
            "project": FakeProject(
                self.source_dir, self.project_dir, target_dir, self.root / "repository",
                buildvers, conventional),
            "execfile": execfile_compat,
            "self": self,
        }
        execfile_compat(STANDARD_ASSEMBLER, globals_dict)
        return target_dir

    def assemble_fast(self, buildvers=("353", "413"), target_name="fast-target"):
        target_dir = self.root / target_name
        fast = load_fast_assembler()
        fast.copy_and_extract_jars(
            self.project_dir, target_dir, "2.13", "1.0", buildvers,
            fast.read_patterns(self.config_dir / "unshimmed-common-from-single-shim.txt"),
            [], ["iceberg-common"])
        return target_dir

    def assert_provider_selection(self, target_dir):
        parallel_world = target_dir / "parallel-world"
        self.assertEqual(
            b"runtime-independent-build-info-event",
            read_bytes(parallel_world, BUILD_INFO_EVENT))
        self.assertEqual(b"aggregator-shared-413", read_bytes(parallel_world, SHARED))
        self.assertEqual(b"aggregator-newer-only", read_bytes(parallel_world, NEWER_ONLY))
        self.assertEqual(b"aggregator-older-only", read_bytes(parallel_world, OLDER_ONLY))
        self.assertFalse((parallel_world / NEWER_IMPL).exists())
        self.assertFalse((parallel_world / OLDER_IMPL).exists())
        self.assertTrue((parallel_world / "spark413" / NEWER_IMPL).is_file())
        self.assertTrue((parallel_world / "spark353" / OLDER_IMPL).is_file())
        self.assertEqual(
            b"version=1.0\nrevision=abc123\ndate=newer\n",
            read_bytes(parallel_world, PRIVATE_BUILD_INFO))
        self.assertFalse((parallel_world / "spark413" / PRIVATE_BUILD_INFO).exists())
        self.assertFalse((parallel_world / "spark353" / PRIVATE_BUILD_INFO).exists())

    def run_dedupe(self, target_dir):
        parallel_world = target_dir / "parallel-world"
        # Root-safe classes must remain binary-compatible across the worlds where they occur.
        # Normalize the synthetic shared class after verifying which provider supplied the root.
        (parallel_world / "spark353" / SHARED).write_bytes(
            read_bytes(parallel_world / "spark413", SHARED))
        env = os.environ.copy()
        env.update({
            "UNSHIM_FAST": "1",
            "UNSHIMMED_COMMON_FROM_SINGLE_SHIM_TXT": str(
                self.config_dir / "unshimmed-common-from-single-shim.txt"),
            "KEEP_IN_SPARK_SHARED_TXT": str(
                self.config_dir / "keep-in-spark-shared.txt"),
            "KEEP_IN_SPARK_SHIM_DIRS_TXT": str(
                self.config_dir / "keep-in-spark-shim-dirs.txt"),
            "UNSHIM_ANALYZER_SCRIPT": str(self.root / "missing-analyzer.py"),
        })
        result = subprocess.run([str(BINARY_DEDUPE)], cwd=target_dir, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True)
        return result

    def assert_final_layout(self, target_dir):
        parallel_world = target_dir / "parallel-world"
        for helper in (SHARED, NEWER_ONLY, OLDER_ONLY):
            self.assertTrue((parallel_world / helper).is_file())
            self.assertFalse((parallel_world / "spark413" / helper).exists())
            self.assertFalse((parallel_world / "spark353" / helper).exists())
        self.assertTrue((parallel_world / "spark413" / NEWER_IMPL).is_file())
        self.assertTrue((parallel_world / "spark353" / OLDER_IMPL).is_file())
        self.assertFalse((parallel_world / "spark353" / NEWER_IMPL).exists())
        self.assertFalse((parallel_world / "spark413" / OLDER_IMPL).exists())
        shared_iceberg = parallel_world / "spark-shared" / "org/apache/iceberg"
        self.assertEqual([], list(shared_iceberg.rglob("*.class")))

    def test_provider_selection_and_dedupe_for_both_assemblers(self):
        for name, assemble in (
                ("standard", self.assemble_standard),
                ("fast", self.assemble_fast)):
            with self.subTest(assembler=name):
                target_dir = assemble()
                self.assert_provider_selection(target_dir)
                result = self.run_dedupe(target_dir)
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assert_final_layout(target_dir)

    def test_multi_digit_patch_provider_selection_for_both_assemblers(self):
        create_artifacts(self.project_dir, "359", "3510")
        create_artifacts(self.project_dir, "3510", "400")
        api_marker = "com/example/ApiProvider.class"
        single_shim_marker = "com/example/SingleShimProvider.class"
        (self.config_dir / "unshimmed-common-from-single-shim.txt").write_text(
            single_shim_marker + "\n")
        for buildver in ("359", "3510", "400"):
            for artifact, marker in (("sql-plugin-api", api_marker),
                                     ("aggregator", single_shim_marker)):
                with zipfile.ZipFile(artifact_path(self.project_dir, artifact, buildver), "a") as jar:
                    jar.writestr(marker, buildver.encode())

        for buildvers, newest in ((("359", "3510"), "3510"),
                                 (("3510", "359"), "3510"),
                                 (("359", "3510", "400"), "400")):
            for name in ("standard", "fast"):
                with self.subTest(buildvers=buildvers, assembler=name):
                    target_name = name + "-" + "-".join(buildvers)
                    if name == "standard":
                        target = self.assemble_standard(
                            buildvers=",".join(buildvers), target_name=target_name)
                    else:
                        target = self.assemble_fast(buildvers, target_name)
                    parallel_world = target / "parallel-world"
                    self.assertEqual(("aggregator-shared-" + newest).encode(),
                                     read_bytes(parallel_world, SHARED))
                    for marker in (api_marker, single_shim_marker):
                        self.assertEqual(newest.encode(), read_bytes(parallel_world, marker))
                    for buildver in buildvers:
                        self.assertEqual(buildver.encode(),
                                         read_bytes(parallel_world / ("spark" + buildver),
                                                    api_marker))

    def test_buildver_order_preserves_vendor_suffix_ties(self):
        key = load_fast_assembler().buildver_sort_key
        self.assertEqual((3, 5, 10, "db143"), key("3510db143"))
        buildvers = ["3510", "359db143", "3510emr", "400", "3510db143", "359"]
        self.assertEqual(["359", "359db143", "3510", "3510db143", "3510emr", "400"],
                         sorted(buildvers, key=key))

    def test_buildver_order_rejects_invalid_targets(self):
        key = load_fast_assembler().buildver_sort_key
        for buildver in ("35", "35100", "35100db143", "3.5.10", "3510DB", "x"):
            with self.subTest(buildver=buildver):
                with self.assertRaisesRegex(ValueError, "three or four digits"):
                    key(buildver)

    def test_rejects_mixed_private_revisions_for_both_assemblers(self):
        older_aggregator = artifact_path(self.project_dir, "aggregator", "353")
        with zipfile.ZipFile(older_aggregator) as jar:
            entries = {name: jar.read(name) for name in jar.namelist()}
        entries[PRIVATE_BUILD_INFO] = b"version=1.0\nrevision=different\n"
        write_jar(older_aggregator, entries)

        for name, assemble in (
                ("standard", self.assemble_standard),
                ("fast", self.assemble_fast)):
            with self.subTest(assembler=name):
                with self.assertRaisesRegex(Exception, "revision differs"):
                    assemble()

    def test_rejects_incomplete_private_build_info_in_conventional_jar(self):
        aggregator = artifact_path(self.project_dir, "aggregator", "413")
        for missing_key in ("version", "revision"):
            with self.subTest(missing_key=missing_key):
                with zipfile.ZipFile(aggregator) as jar:
                    entries = {name: jar.read(name) for name in jar.namelist()}
                properties = {
                    "version": "1.0",
                    "revision": "abc123",
                }
                del properties[missing_key]
                entries[PRIVATE_BUILD_INFO] = "".join(
                    "%s=%s\n" % item for item in properties.items()).encode()
                write_jar(aggregator, entries)

                with self.assertRaisesRegex(Exception, "missing %s" % missing_key):
                    self.assemble_standard(
                        buildvers="413", conventional=True,
                        target_name="conventional-%s-target" % missing_key)

                create_artifacts(self.project_dir)

    def test_dedupe_rejects_runtime_dependent_build_info_event(self):
        target_dir = self.assemble_standard()
        event = target_dir / "parallel-world" / "spark353" / BUILD_INFO_EVENT
        event.write_bytes(b"runtime-dependent-build-info-event")

        result = self.run_dedupe(target_dir)

        self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn(
            "%s is not bitwise-identical across shims" % BUILD_INFO_EVENT,
            result.stderr)


if __name__ == "__main__":
    unittest.main()
