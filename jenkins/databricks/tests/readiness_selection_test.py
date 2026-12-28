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

"""Exercise Databricks CI test selection without installing or starting Spark."""

from contextlib import ExitStack
from importlib.util import find_spec
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


class ReadinessSelectionTest(unittest.TestCase):
    @staticmethod
    def split_modules():
        """Read module entries, leaving license comments and blank lines out of the fixture."""
        path = Path(__file__).resolve().parents[1] / "premerge-part2-modules.txt"
        return [line for line in path.read_text().splitlines() if line and not line.startswith("#")]

    def stub_spark(self, root, jar_dir, env):
        spark = root / "spark"
        (spark / "bin").mkdir(parents=True)
        (spark / "python").mkdir()
        (spark / "python/pyspark.py").write_text('__version__ = "4.0.0"\n')
        pyspark = spark / "bin/pyspark"
        pyspark.write_text('#!/bin/bash\necho "Using Scala version 2.13.16"\n')
        pyspark.chmod(0o755)
        submit = spark / "bin/spark-submit"
        # Simulate pytest writing its relative --junitxml argument from the launcher's cwd.
        submit.write_text(
            '#!/bin/bash\n'
            'for arg; do\n'
            '    case "$arg" in\n'
            '        --junitxml=*)\n'
            '            printf "<testsuite>%s</testsuite>\\n" "$DELTA_REPORT" > "${arg#*=}"\n'
            '            exit $? ;;\n'
            '    esac\n'
            'done\n'
            'exit 2\n')
        submit.chmod(0o755)
        (spark / "bin/python").symlink_to(sys.executable)
        # The launcher checks for zip even though this fixture has no archives to edit.
        (spark / "bin/zip").symlink_to("/bin/false")
        (jar_dir / "rapids-4-spark_2.13-test.jar").touch()
        (jar_dir / "rapids-4-spark-integration-tests_2.13-test-spark400db173.jar").touch()
        env.update(SPARK_HOME=str(spark), SPARK_SHIM_VER="spark400db173", TEST_PARALLEL="1",
                   BASE_SPARK_VERSION="4.0.0", PYSP_TEST_spark_master="local[2]",
                   PATH=str(spark / "bin") + os.pathsep + env["PATH"])

    def run_script(self, version="18.3.", mode="CI_PART1", hook=True,
                   override=None, extra_envs="", upstream="1", hook_exit=0, delta_exit=0,
                   jar_path="", delta_report="<testcase name='test_delta_scan_read'/>",
                   unsafe_delta_directory=False, integration_runner=None, test_type="nightly", layout=None,
                   archive_env=None, home_dir=None, db_target_tests=None):
        script = Path(__file__).resolve().parents[1] / "test.sh"
        with ExitStack() as workspaces:
            for _ in range(10):
                directory = workspaces.enter_context(
                    tempfile.TemporaryDirectory(dir="/tmp" if integration_runner else None))
                root = Path(directory)
                # The real runner retries if the full path can trigger SPARK-44242.
                if integration_runner is None or not re.search(r"[xX][mM][xXsS]",
                                                               str(root.resolve())):
                    break
            else:
                self.fail("Could not create a Spark-safe fixture directory")
            run_root = root / jar_path if jar_path else root
            db_dir = run_root / "jenkins/databricks"
            db_dir.mkdir(parents=True)
            (db_dir / "setup.sh").write_text(":\n")
            (db_dir / "common_vars.sh").write_text(
                'if [[ -n "$EXTRA_ENVS" ]]; then\n'
                "    export ${EXTRA_ENVS//','/' '}\n"
                'fi\n')
            integration_dir = run_root / "integration_tests"
            integration_dir.mkdir()
            modules = script.with_name("premerge-part2-modules.txt")
            shutil.copyfile(modules, db_dir / modules.name)
            sources = integration_dir / "src/main/python"
            sources.mkdir(parents=True)
            for module in self.split_modules():
                (sources / module).touch()
            (integration_dir / "run_pyspark_from_build.sh").write_text(
                'echo "PRODUCT_TEST $*"\necho "TEST_FILES ${TESTS:-}"\n'
                'if [[ -n "$SELECTION_RECORD" && ! -e "$SELECTION_RECORD" ]]; then\n'
                '    printf "%s\\0" "${TESTS:-}" "$@" > "$SELECTION_RECORD"\n'
                'fi\n'
                'if [[ " $* " == *" --delta_lake "* ]]; then\n'
                f'  if [[ {delta_exit} != 0 ]]; then exit {delta_exit}; fi\n'
                '  if [[ -n "$LOCAL_JAR_PATH" ]]; then\n'
                '    [[ "$LOCAL_JAR_PATH" == "$PWD" && "$DRIVER_MEMORY" == 4g &&\n'
                '       "$RUN_DIR" == "$PWD"/integration_tests/target/run_dir-* ]] || exit 2\n'
                '    echo "DELTA_RUN_DIR $RUN_DIR"\n'
                '    if [[ -n "$DELTA_REPORT" ]]; then\n'
                '      printf "<testsuite>%s</testsuite>\\n" "$DELTA_REPORT" '
                '> "$RUN_DIR/TEST-pytest-delta.xml"\n'
                '    fi\n'
                '  fi\n'
                'fi\n')
            if jar_path:
                # A passing report from another pass must not satisfy the Delta pass.
                other_run = integration_dir / "target/run_dir-other"
                other_run.mkdir(parents=True)
                (other_run / "TEST-pytest-other.xml").write_text(
                    '<testsuite><testcase name="test_unrelated"/></testsuite>\n')
            startup = root / "startup.sh"
            startup.write_text(f'echo "READINESS $1"\nexit {hook_exit}\n')
            # Keep the actual control flow, with external setup/Spark calls stubbed.
            (root / "test.sh").write_text(script.read_text().replace(
                'SOURCE_PATH="/home/ubuntu/spark-rapids"', f'SOURCE_PATH="{root}"'))
            home = Path(home_dir) if home_dir is not None else root
            env = {key: value for key, value in os.environ.items()
                   if key in {"PATH", "LANG"}}
            if archive_env is None:
                (home / "spark-3.3.0-bin-hadoop3").mkdir(exist_ok=True)
            else:
                env.update(archive_env)
            env.update(HOME=str(home), LOCAL_JAR_PATH=jar_path, DELTA_REPORT=delta_report,
                       BASE_SPARK_VERSION="3.3.0", TEST_MODE=mode,
                       EXTRA_ENVS=extra_envs, WITH_DEFAULT_UPSTREAM_SHIM=upstream,
                       TEST_TYPE=test_type, PYSPARK_PYTHON=sys.executable,
                       PYSP_TEST_spark_databricks_clusterUsageTags_sparkVersion=version)
            if layout is not None:
                env["DB_TEST_LAYOUT"] = layout
            if db_target_tests is not None:
                env["DB_TARGET_TESTS"] = db_target_tests
            if integration_runner is not None:
                shutil.copyfile(integration_runner, integration_dir / "run_pyspark_from_build.sh")
                self.stub_spark(root, run_root, env)
            if unsafe_delta_directory:
                mock_bin = root / "bin"
                mock_bin.mkdir()
                mktemp = mock_bin / "mktemp"
                mktemp.write_text(
                    '#!/bin/bash\n'
                    'if [[ ! -f "$HOME/unsafe_name_attempted" ]]; then\n'
                    '    touch "$HOME/unsafe_name_attempted"\n'
                    '    dir=${2%XXXXXX}XmxABC\n'
                    'else\n'
                    '    [[ ! -e "${2%XXXXXX}XmxABC" ]] || exit 1\n'
                    '    dir=${2%XXXXXX}abcdef\n'
                    'fi\n'
                    'mkdir "$dir" && printf "%s\\n" "$dir"\n')
                mktemp.chmod(0o755)
                env["PATH"] = str(mock_bin) + os.pathsep + env["PATH"]
            if hook:
                env["SPARK_STARTUP_CHECK"] = str(startup)
            if override is not None:
                env["SPARK_READINESS_ONLY"] = override
            result = subprocess.run(["bash", str(root / "test.sh")], env=env,
                                    cwd=root, text=True, capture_output=True,
                                    check=False, timeout=30)
            if integration_runner is not None:
                reports = list(integration_dir.glob("target/run_dir-delta-*/TEST-pytest-*.xml"))
                self.assertEqual(len(reports), 1, result.stderr)
                self.assertEqual(reports[0].read_text(),
                                 f"<testsuite>{delta_report}</testsuite>\n")
            return result

    def test_distribution_cache_recovery(self):
        """Exercise both driver installers on fresh homes without rsync or network."""
        def make_archive(path, entries):
            with tarfile.open(path, "w:gz") as archive:
                for name, kind, mode, payload in entries:
                    member = tarfile.TarInfo(name)
                    member.type = kind
                    member.mode = mode
                    member.size = len(payload)
                    archive.addfile(member, BytesIO(payload) if payload else None)

        for product, distribution, executable in (("MAVEN", "apache-maven-3.8.1", "mvn"),
                                                  ("SPARK", "spark-3.3.0-bin-hadoop3", "spark-submit")):
            with self.subTest(product=product), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                upstream = root / "upstream.tgz"
                good_entry = (f"{distribution}/bin/{executable}", tarfile.REGTYPE, 0o755, b"tool")
                make_archive(upstream, [good_entry])
                good = upstream.read_bytes()
                cache_dir = root / "cache"
                cache_dir.mkdir()
                cache = cache_dir / "cached.tgz"
                downloads = root / "downloads"
                stubs = root / "bin"
                stubs.mkdir()
                # Explicitly block rsync to prove neither installer depends on it.
                for name, command in {
                    "sudo": "exit 0",
                    "mvn": "exit 23",
                    "rsync": "exit 127",
                    "wget": (
                        'out=""; url=""\n'
                        'while [ "$#" -gt 0 ]; do\n'
                        '  case "$1" in\n'
                        '    -O) out="$2"; shift 2 ;;\n'
                        '    --*) shift ;;\n'
                        '    *) url="$1"; shift ;;\n'
                        '  esac\n'
                        'done\n'
                        'echo fetch >> "$DOWNLOADS"\n'
                        'if [ "${WGET_FAIL:-0}" = "1" ]; then exit 4; fi\n'
                        'cp -- "$url" "$out"\n'
                    ),
                }.items():
                    stub = stubs / name
                    stub.write_text(f"#!/bin/sh\n{command}\n")
                    stub.chmod(0o755)
                base_env = {
                    f"{product}_URL": str(upstream),
                    f"{product}_CACHE_FILE": str(cache),
                    "DBFS_CACHE_DIR": str(root / "unused-default-dir"),
                    "DOWNLOADS": str(downloads),
                    "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
                }

                def run_installer(expect_success, extra=None, existing_home=None):
                    """Stop the Maven build at its first mvn invocation; run the stubbed Spark tests normally."""
                    run_env = {**base_env, **(extra or {})}
                    with ExitStack() as stack:
                        home = existing_home or Path(stack.enter_context(tempfile.TemporaryDirectory(dir=tmp)))
                        if product == "SPARK":
                            result = self.run_script(archive_env=run_env, home_dir=home)
                            self.assertEqual(result.returncode == 0, expect_success, result.stderr)
                            self.assertEqual("PRODUCT_TEST" in result.stdout, expect_success, result.stdout)
                        else:
                            result = subprocess.run(
                                ["bash", Path(__file__).resolve().parents[1] / "build.sh"],
                                env={**run_env, "HOME": str(home)}, cwd=home, text=True,
                                capture_output=True, timeout=30,
                            )
                            self.assertEqual(result.returncode == 23, expect_success, result.stderr)
                        self.assertEqual((home / distribution / "bin" / executable).is_file(),
                                         expect_success or existing_home is not None)
                        self.assertEqual(list(home.glob(".*-install.*")), [])
                        return result

                # 1. Truncated cache recovers via download and repairs cache without leaving temp files.
                cache.write_bytes(good[:len(good) // 2])
                run_installer(True)
                self.assertEqual(cache.read_bytes(), good)
                self.assertEqual(list(cache_dir.glob(".*")), [])

                # 2. Valid cache hit reuses cached archive without invoking wget.
                upstream.unlink()
                self.assertIn("Using cached", run_installer(True).stdout)
                self.assertEqual(downloads.read_text().splitlines(), ["fetch"])

                # 3. Existing installed distribution skips both cache and download.
                with tempfile.TemporaryDirectory(dir=tmp) as preinstalled:
                    pre = Path(preinstalled)
                    (pre / distribution / "bin").mkdir(parents=True)
                    exe = pre / distribution / "bin" / executable
                    exe.write_bytes(b"tool")
                    exe.chmod(0o755)
                    cache.unlink()
                    run_installer(True, existing_home=pre)
                    self.assertEqual(downloads.read_text().splitlines(), ["fetch"])

                # 4. Wrong-layout archives in cache (missing exe, non-exec, dir at bin/exe) recover via download.
                upstream.write_bytes(good)
                wrong_layouts = (
                    ("missing-bin", [(f"{distribution}/README", tarfile.REGTYPE, 0o644, b"hi")]),
                    ("non-exec", [(f"{distribution}/bin/{executable}", tarfile.REGTYPE, 0o644, b"tool")]),
                    ("dir-at-bin", [(f"{distribution}/bin/{executable}", tarfile.DIRTYPE, 0o755, b"")]),
                )
                for label, entries in wrong_layouts:
                    with self.subTest(wrong_cache=label):
                        make_archive(cache, entries)
                        run_installer(True)
                        self.assertEqual(cache.read_bytes(), good)

                # 5. Invalid download (corrupt bytes, wrong layout, wget transport failure) fails without caching.
                for label, setup_fn, extra in (
                    ("corrupt", lambda: upstream.write_bytes(b"not an archive"), None),
                    ("wrong-layout", lambda: make_archive(upstream, wrong_layouts[2][1]), None),
                    ("transport", lambda: upstream.write_bytes(good), {"WGET_FAIL": "1"}),
                ):
                    with self.subTest(bad_download=label):
                        if cache.exists():
                            cache.unlink()
                        setup_fn()
                        run_installer(False, extra=extra)
                        self.assertFalse(cache.exists())
                        self.assertEqual(list(cache_dir.glob(".*")), [])

                # 6. Unwritable cache directory or directory-at-cache-path warns and still installs.
                upstream.write_bytes(good)
                ro_dir = root / "readonly-cache"
                ro_dir.mkdir()
                ro_dir.chmod(0o555)
                try:
                    if os.geteuid() != 0:
                        res = run_installer(True, extra={f"{product}_CACHE_FILE": str(ro_dir / "cached.tgz")})
                        self.assertIn("Could not cache", res.stderr)
                        self.assertFalse((ro_dir / "cached.tgz").exists())
                finally:
                    ro_dir.chmod(0o755)

                dir_target = root / "cache-is-a-dir"
                dir_target.mkdir()
                res = run_installer(True, extra={f"{product}_CACHE_FILE": str(dir_target)})
                self.assertIn("Could not cache", res.stderr)
                self.assertEqual(list(dir_target.iterdir()), [])

                file_parent = root / "cache-parent-is-a-file"
                file_parent.write_bytes(b"x")
                res = run_installer(True, extra={f"{product}_CACHE_FILE": str(file_parent / "cached.tgz")})
                self.assertIn("Could not cache", res.stderr)

    def test_ci_runs_integration_tests_for_dbr_183(self):
        for mode in ("DEFAULT", "CI_PART1", "CI_PART2"):
            with self.subTest(mode=mode):
                result = self.run_script(mode=mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("READINESS databricks", result.stdout)
                self.assertEqual("READINESS upstream" in result.stdout, mode != "CI_PART2")
                self.assertIn("PRODUCT_TEST", result.stdout)
                if mode == "CI_PART1":
                    self.assertNotIn("--delta_lake", result.stdout)
                else:
                    self.assertIn("-m delta_lake --delta_lake", result.stdout)

    def test_manual_and_other_runtimes_keep_integration_tests(self):
        for version, hook in (("18.3.", False), ("17.3.", True),
                              ("18.30.", True), ("19.3.", True)):
            for mode in ("DEFAULT", "CI_PART1", "CI_PART2"):
                with self.subTest(version=version, hook=hook, mode=mode):
                    result = self.run_script(version=version, hook=hook, mode=mode)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("PRODUCT_TEST", result.stdout)
                    self.assertEqual("READINESS databricks" in result.stdout, hook)

    def test_explicit_zero_enables_integration_tests(self):
        for mode in ("DEFAULT", "CI_PART1", "CI_PART2"):
            with self.subTest(mode=mode):
                result = self.run_script(mode=mode, override="0")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("READINESS databricks", result.stdout)
                self.assertIn("PRODUCT_TEST", result.stdout)
        result = self.run_script(extra_envs="SPARK_READINESS_ONLY=0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PRODUCT_TEST", result.stdout)

    def test_disabled_upstream_shim_only_checks_native_spark(self):
        result = self.run_script(upstream="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("READINESS databricks", result.stdout)
        self.assertNotIn("READINESS upstream", result.stdout)
        self.assertIn("PRODUCT_TEST", result.stdout)

    def test_ci_part2_includes_files_matched_by_part1_substrings(self):
        result = self.run_script(mode="CI_PART2")
        self.assertEqual(result.returncode, 0, result.stderr)
        files = next(line.removeprefix("TEST_FILES ").split()
                     for line in result.stdout.splitlines()
                     if line.startswith("TEST_FILES ") and line != "TEST_FILES ")
        self.assertEqual(set(files), {"json_test.py", "get_json_test.py", "orc_test.py",
                                      "parquet_test.py", "parquet_testing_test.py",
                                      "sort_test.py", "window_function_test.py"})

    def test_other_runtimes_and_manual_runs_keep_delta_lake(self):
        for version, hook in (("17.3.", True), ("18.3.", False)):
            with self.subTest(version=version, hook=hook):
                result = self.run_script(version=version, hook=hook, mode="CI_PART2")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--delta_lake", result.stdout)

    def test_explicit_delta_only_mode_is_preserved(self):
        result = self.run_script(mode="DELTA_LAKE_ONLY")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m delta_lake --delta_lake", result.stdout)

    def test_explicit_readiness_requires_hook_and_supported_mode(self):
        result = self.run_script(hook=False, override="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires the CI Spark readiness hook", result.stderr)
        result = self.run_script(mode="DELTA_LAKE_ONLY", override="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not support TEST_MODE=DELTA_LAKE_ONLY", result.stderr)

    def test_explicit_readiness_override_is_preserved_for_other_runtimes(self):
        result = self.run_script(version="17.3.", override="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("READINESS databricks", result.stdout)
        self.assertNotIn("PRODUCT_TEST", result.stdout)

    def test_failed_readiness_still_fails_ci(self):
        result = self.run_script(hook_exit=9)
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertNotIn("PRODUCT_TEST", result.stdout)

    def test_failed_delta_suite_stops_ci_part2(self):
        result = self.run_script(mode="CI_PART2", delta_exit=7)
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIn("-m delta_lake --delta_lake", result.stdout)
        self.assertNotIn("-m shuffle_test", result.stdout)
        self.assertNotIn("--pyarrow_test", result.stdout)

    def test_specialized_test_modes_do_not_default_to_readiness_only(self):
        for mode in ("DELTA_LAKE_ONLY", "MULTITHREADED_SHUFFLE", "PYARROW_ONLY"):
            with self.subTest(mode=mode):
                result = self.run_script(mode=mode)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("PRODUCT_TEST", result.stdout)

    def test_prebuilt_default_and_split_modes(self):
        for mode in ("DEFAULT", "CI_PART1", "CI_PART2"):
            with self.subTest(mode=mode):
                result = self.run_script(mode=mode, jar_path="./prebuilt jars", upstream="0")
                self.assertEqual(result.returncode, 0, result.stderr)
                for args in ("-m delta_lake --delta_lake", "-k cache_test",
                             "-m shuffle_test", "-m pyarrow_test --pyarrow_test"):
                    self.assertEqual(args in result.stdout, mode != "CI_PART1")
                self.assertEqual("TEST_FILES json_test.py" in result.stdout, mode == "CI_PART2")

    def test_source_premerge_moves_only_named_modules_between_normal_passes(self):
        modules = self.split_modules()
        self.assertTrue(modules)
        self.assertEqual(len(modules), len(set(modules)))
        for mode in ("CI_PART1", "CI_PART2"):
            legacy = self.run_script(mode=mode, test_type="pre-commit", upstream="0")
            self.assertEqual(legacy.returncode, 0, legacy.stderr)
            for reduced in ("true", "false"):
                result = self.run_script(mode=mode, test_type="pre-commit", upstream="0", layout="timed",
                                         extra_envs=f"REDUCED_IT={reduced}")
                self.assertEqual(result.returncode, 0, result.stderr)
                normalized = re.sub(r"--ignore=/\S+/src/main/python/", "--ignore=", result.stdout)
                expected = " ".join(f"--ignore={name}" if mode == "CI_PART1" else name for name in modules)
                self.assertEqual(normalized.count(expected), 1)
                self.assertEqual(normalized.replace(" " + expected, ""), legacy.stdout)
        for args in (dict(test_type="nightly"), dict(test_type="pre-commit", jar_path="./prebuilt"),
                     dict(test_type="pre-commit", extra_envs="TESTS=csv_test.py")):
            result = self.run_script(mode="CI_PART1", upstream="0", layout="timed", **args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("--ignore=", result.stdout)

    @unittest.skipUnless(find_spec("pytest"), "Real collection requires pytest; launcher argument checks still run")
    def test_pytest_collects_moved_modules_only_in_part2_from_run_directory(self):
        moved = self.split_modules()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "integration_tests"
            sources = root / "src/main/python"
            sources.mkdir(parents=True)
            run_dir = root / "target/run_dir-collection"
            run_dir.mkdir(parents=True)

            def selection(mode, layout, reduced):
                record = run_dir / f"{mode}-{layout}-{reduced}.args"
                extra_envs = f"LOCAL_ROOTDIR={root},SELECTION_RECORD={record},REDUCED_IT={reduced}"
                result = self.run_script(mode=mode, layout=layout, test_type="pre-commit", upstream="0",
                                         extra_envs=extra_envs)
                self.assertEqual(result.returncode, 0, result.stderr)
                files, *args = record.read_text().removesuffix("\0").split("\0")
                # Bare pytest needs only the file and keyword selectors, without Spark's plugin options.
                return files.split(), [arg for arg in args if not arg.startswith(("--runtime_env=", "--test_type="))]

            previous, _ = selection("CI_PART2", "legacy", "false")
            control = "unrelated_test.py"
            for module in [*previous, *moved, control]:
                (sources / module).write_text("def test_example(): pass\n")

            for reduced in ("false", "true"):
                for mode, expected in (("CI_PART1", [control]), ("CI_PART2", previous + moved)):
                    with self.subTest(mode=mode, reduced=reduced):
                        files, args = selection(mode, "timed", reduced)
                        paths = [sources / name for name in files] if files else [sources]
                        result = subprocess.run(
                            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                             "--rootdir", root, *paths, *args], cwd=run_dir, text=True, capture_output=True,
                            env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
                            timeout=30)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        collected = [Path(line.split("::")[0]).name for line in result.stdout.splitlines()
                                     if line.endswith("::test_example")]
                        self.assertCountEqual(collected, expected)

    def test_prebuilt_specialized_modes_launch_only_the_requested_suite(self):
        for mode, args in (("DELTA_LAKE_ONLY", "-m delta_lake --delta_lake"),
                           ("MULTITHREADED_SHUFFLE", "-m shuffle_test"),
                           ("PYARROW_ONLY", "-m pyarrow_test --pyarrow_test")):
            with self.subTest(mode=mode):
                result = self.run_script(mode=mode, jar_path="./prebuilt jars")
                self.assertEqual(result.returncode, 0, result.stderr)
                launches = [line for line in result.stdout.splitlines()
                            if line.startswith("PRODUCT_TEST ")]
                self.assertEqual(len(launches), 1, result.stdout)
                self.assertIn(args, launches[0])

    def test_prebuilt_delta_requires_a_passing_result_from_this_run(self):
        for report in ("", "<testcase name='test_delta_scan_read'><skipped/></testcase>"):
            with self.subTest(report=report):
                result = self.run_script(mode="DELTA_LAKE_ONLY", jar_path="./prebuilt jars",
                                         delta_report=report)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("No passing Delta Lake tests found", result.stderr)

    def test_prebuilt_delta_failure_preserves_pytest_exit_status(self):
        result = self.run_script(mode="DELTA_LAKE_ONLY", jar_path="./prebuilt jars", delta_exit=7)
        self.assertEqual(result.returncode, 7, result.stderr)

    @unittest.skipUnless(sys.platform == "linux", "The integration runner uses Linux utilities")
    def test_prebuilt_delta_report_from_integration_runner(self):
        runner = (Path(__file__).resolve().parents[3] /
                  "integration_tests/run_pyspark_from_build.sh")
        for skipped, outcome in ((False, ""), (True, "<skipped/>")):
            with self.subTest(skipped=skipped):
                result = self.run_script(
                    version="17.3.", mode="DELTA_LAKE_ONLY", jar_path="./jars",
                    integration_runner=runner,
                    delta_report=f"<testcase name='test_delta_scan_read'>{outcome}</testcase>")
                self.assertEqual(result.returncode, int(skipped), result.stderr)
                if skipped:
                    self.assertIn("No passing Delta Lake tests found", result.stderr)

    def test_prebuilt_relative_path_from_extra_envs_stays_absolute(self):
        result = self.run_script(mode="DELTA_LAKE_ONLY", jar_path="./jars",
                                 extra_envs="LOCAL_JAR_PATH=./jars")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DELTA_RUN_DIR", result.stdout)

    def test_prebuilt_delta_retries_unsafe_report_directory_name(self):
        result = self.run_script(mode="DELTA_LAKE_ONLY", jar_path="./prebuilt jars",
                                 unsafe_delta_directory=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("run_dir-delta-abcdef", result.stdout)

    def test_invalid_mode_and_missing_prebuilt_path_fail(self):
        result = self.run_script(mode="UNSUPPORTED", jar_path="./prebuilt jars")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unsupported TEST_MODE=UNSUPPORTED", result.stderr)
        self.assertNotIn("PRODUCT_TEST", result.stdout)

        result = self.run_script(extra_envs="LOCAL_JAR_PATH=missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Prebuilt jar directory does not exist: missing", result.stderr)
        self.assertNotIn("PRODUCT_TEST", result.stdout)

    def test_delta_lake_only_precommit_runs_only_delta_with_databricks_readiness(self):
        for version in ("17.3.", "18.3."):
            for reduced in ("false", "true"):
                with self.subTest(version=version, reduced=reduced):
                    result = self.run_script(
                        version=version, mode="DELTA_LAKE_ONLY", hook=True,
                        test_type="pre-commit", extra_envs=f"REDUCED_IT={reduced}")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("READINESS databricks", result.stdout)
                    self.assertNotIn("READINESS upstream", result.stdout)
                    launches = [line for line in result.stdout.splitlines()
                                if line.startswith("PRODUCT_TEST ")]
                    self.assertEqual(len(launches), 1, result.stdout)
                    self.assertIn("--runtime_env=databricks -m delta_lake --delta_lake --test_type=pre-commit",
                                  launches[0])
                    self.assertIn(f"REDUCED_IT={reduced}", result.stderr)
                    self.assertIn("DRIVER_MEMORY=4g", result.stderr)
                    for excluded in ("-k cache_test", "-m shuffle_test", "--pyarrow_test", "json_test.py"):
                        self.assertNotIn(excluded, result.stdout)

        failed_readiness = self.run_script(mode="DELTA_LAKE_ONLY", hook=True, hook_exit=9, test_type="pre-commit")
        self.assertEqual(failed_readiness.returncode, 9, failed_readiness.stderr)
        self.assertNotIn("PRODUCT_TEST", failed_readiness.stdout)

        failed_delta = self.run_script(mode="DELTA_LAKE_ONLY", hook=True, delta_exit=7, test_type="pre-commit")
        self.assertEqual(failed_delta.returncode, 7, failed_delta.stderr)
        self.assertIn("READINESS databricks", failed_delta.stdout)

    def test_blossom_legacy_part1_and_part2_modes_unchanged(self):
        for test_type in ("pre-commit", "nightly"):
            with self.subTest(mode="CI_PART1", test_type=test_type):
                p1 = self.run_script(mode="CI_PART1", hook=True, test_type=test_type)
                self.assertEqual(p1.returncode, 0, p1.stderr)
                self.assertIn("READINESS databricks", p1.stdout)
                self.assertIn("READINESS upstream", p1.stdout)
                self.assertIn(f"--test_type={test_type}", p1.stdout)
                self.assertNotIn("--delta_lake", p1.stdout)
                self.assertNotIn("-k cache_test", p1.stdout)
                self.assertNotIn("-m shuffle_test", p1.stdout)
                self.assertNotIn("--pyarrow_test", p1.stdout)
            with self.subTest(mode="CI_PART2", test_type=test_type):
                p2 = self.run_script(mode="CI_PART2", hook=True, test_type=test_type)
                self.assertEqual(p2.returncode, 0, p2.stderr)
                self.assertIn("READINESS databricks", p2.stdout)
                self.assertNotIn("READINESS upstream", p2.stdout)
                self.assertIn("TEST_FILES json_test.py", p2.stdout)
                self.assertIn("-k cache_test", p2.stdout)
                self.assertIn(f"-m delta_lake --delta_lake --test_type={test_type}", p2.stdout)
                self.assertIn("-m shuffle_test", p2.stdout)
                self.assertIn("-m pyarrow_test --pyarrow_test", p2.stdout)

    def test_targeted_and_delta_db_target_tests_and_rejections(self):
        # TEST_MODE=TARGETED passes DB_TARGET_TESTS to TESTS, disables RANDOM_SELECT, and preserves REDUCED_IT.
        for reduced in ("false", "true"):
            with self.subTest(mode="TARGETED", reduced=reduced):
                result = self.run_script(
                    mode="TARGETED", hook=True, test_type="pre-commit",
                    extra_envs=f"REDUCED_IT={reduced}",
                    db_target_tests="csv_test.py::test_a parquet_test.py")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("READINESS databricks", result.stdout)
                self.assertNotIn("READINESS upstream", result.stdout)
                launches = [line for line in result.stdout.splitlines() if line.startswith("PRODUCT_TEST ")]
                self.assertEqual(len(launches), 1, result.stdout)
                self.assertIn("--runtime_env=databricks --test_type=pre-commit", launches[0])
                self.assertIn("TEST_FILES csv_test.py::test_a parquet_test.py", result.stdout)
                self.assertIn("RANDOM_SELECT=", result.stderr)
                self.assertIn(f"REDUCED_IT={reduced}", result.stderr)
                for excluded in ("--delta_lake", "-k cache_test", "-m shuffle_test", "--pyarrow_test"):
                    self.assertNotIn(excluded, result.stdout)

        # TEST_MODE=DELTA_LAKE_ONLY with DB_TARGET_TESTS passes TESTS + RANDOM_SELECT= + DRIVER_MEMORY=4g.
        for reduced in ("false", "true"):
            with self.subTest(mode="DELTA_LAKE_ONLY", reduced=reduced):
                result = self.run_script(
                    mode="DELTA_LAKE_ONLY", hook=True, test_type="pre-commit",
                    extra_envs=f"REDUCED_IT={reduced}",
                    db_target_tests="delta_lake_test.py::test_delta_a")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("READINESS databricks", result.stdout)
                self.assertNotIn("READINESS upstream", result.stdout)
                launches = [line for line in result.stdout.splitlines() if line.startswith("PRODUCT_TEST ")]
                self.assertEqual(len(launches), 1, result.stdout)
                self.assertIn("-m delta_lake --delta_lake --test_type=pre-commit", launches[0])
                self.assertIn("TEST_FILES delta_lake_test.py::test_delta_a", result.stdout)
                self.assertIn("DRIVER_MEMORY=4g", result.stderr)
                self.assertIn("RANDOM_SELECT=", result.stderr)
                self.assertIn(f"REDUCED_IT={reduced}", result.stderr)

        # Reject invalid DB_TARGET_TESTS / TARGETED combinations before running any product tests.
        for label, kwargs, expected_err in (
            ("extra-envs", dict(mode="TARGETED", extra_envs="DB_TARGET_TESTS=csv_test.py"),
             "must be passed directly in the environment, not via EXTRA_ENVS"),
            ("local-jar-path", dict(mode="DELTA_LAKE_ONLY", jar_path="./prebuilt jars", db_target_tests="delta_lake_test.py"),
             "not supported with LOCAL_JAR_PATH"),
            ("readiness-only", dict(mode="CI_PART1", override="1", db_target_tests="csv_test.py"),
             "not supported with SPARK_READINESS_ONLY=1"),
            ("ci-part1-with-targets", dict(mode="CI_PART1", db_target_tests="csv_test.py"),
             "only supported with TEST_MODE=DELTA_LAKE_ONLY or TARGETED"),
            ("targeted-without-targets", dict(mode="TARGETED"),
             "TEST_MODE=TARGETED requires non-empty DB_TARGET_TESTS"),
        ):
            with self.subTest(reject=label):
                result = self.run_script(**kwargs)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected_err, result.stderr)
                self.assertNotIn("PRODUCT_TEST", result.stdout)

    def test_blossom_modes_unchanged_when_db_target_tests_unset(self):
        for mode, expect_upstream, expect_delta, expect_part2 in (
            ("DEFAULT", True, True, False),
            ("CI_PART1", True, False, False),
            ("CI_PART2", False, True, True),
            ("DELTA_LAKE_ONLY", False, True, False),
        ):
            with self.subTest(mode=mode):
                result = self.run_script(mode=mode, hook=True, test_type="pre-commit")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("READINESS databricks", result.stdout)
                self.assertEqual("READINESS upstream" in result.stdout, expect_upstream)
                self.assertEqual("-m delta_lake --delta_lake --test_type=pre-commit" in result.stdout, expect_delta)
                self.assertEqual("TEST_FILES json_test.py" in result.stdout, expect_part2)
                self.assertNotIn("DB_TARGET_TESTS", result.stdout)


if __name__ == "__main__":
    unittest.main()
