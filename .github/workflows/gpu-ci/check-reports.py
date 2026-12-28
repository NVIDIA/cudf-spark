# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage only this shim's unit-test JUnit evidence across reactor modules, including failed and parallel runs."""

import os
from pathlib import Path
import shutil
import sys
from xml.etree import ElementTree as ET


def check_real(path):
    """Reject symlinked JUnit files or directories before reading or traversing them."""
    if path.is_symlink() or (path.exists() and path.resolve() != path):
        raise ValueError(f"Refusing to upload a linked JUnit report: {path}")


def module_reports(project, shim):
    """Find non-tests Maven reactor module JUnit report directories for this shim."""
    excluded = {"tests", "scala2.13", "target", "thirdparty", "control", "skills"}
    if not project.is_dir():
        return []
    found = []
    for child in sorted(project.iterdir()):
        if child.name.startswith(".") or child.name in excluded or child.is_symlink() or not child.is_dir():
            continue
        candidates = [(child.name, child)]
        for nested in sorted(child.iterdir()):
            if nested.name.startswith(".") or nested.name in ("target", "src") or nested.is_symlink() or not nested.is_dir():
                continue
            candidates.append((f"{child.name}/{nested.name}", nested))
        for name, mod in candidates:
            if not (mod / "pom.xml").is_file():
                continue
            target_dir = mod / "target"
            check_real(target_dir)
            shim_dir = target_dir / f"spark{shim}"
            check_real(shim_dir)
            classified = shim_dir / "surefire-reports"
            unclassified = target_dir / "surefire-reports"
            check_real(classified)
            check_real(unclassified)
            has_classified = any(classified.rglob("TEST-*.xml"))
            if has_classified:
                found.append((name, classified))
            if any(unclassified.rglob("TEST-*.xml")):
                found.append((f"{name}-unclassified" if has_classified else name, unclassified))
    return found


def stage(reports, destination, filecache=False, expected=None, required=True, root=None):
    """Stage JUnit reports; return 0 on success, 3 for skipped target suites that need a full rerun, or 1 on failure."""
    cwd = Path.cwd().resolve() if root is None else root
    check_real(reports.parent)
    check_real(reports)
    cases = skipped = failures = invalid = 0
    observed = set()
    executed = set()
    for path in sorted(reports.rglob("TEST-*.xml")):
        check_real(path)
        if not path.is_file():
            raise ValueError(f"Refusing to upload a linked JUnit report: {path}")
        target = destination / path.relative_to(reports)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        try:
            suite = ET.parse(target).getroot()
        except ET.ParseError as exc:
            print(f"Invalid JUnit report {path}: {exc}", file=sys.stderr)
            invalid += 1
            continue
        tests = list(suite.iter("testcase"))
        file_failures = sum(1 for tag in ("failure", "error") for _ in suite.iter(tag))
        bad_counts = any((suite.get(field) if expected else suite.get(field, "0")) != "0"
                         for field in ("errors", "failures"))
        if (suite.tag != "testsuite" or suite.get("tests") != str(len(tests))
                or (bad_counts and (expected or not file_failures))):
            print(f"Incomplete or failed ScalaTest JUnit report: {path}", file=sys.stderr)
            invalid += 1
        cases += len(tests)
        skipped += sum(test.find("skipped") is not None for test in tests)
        failures += file_failures
        observed.update(test.get("classname", "") for test in tests)
        executed.update(test.get("classname", "") for test in tests if test.find("skipped") is None)
    print(f"{reports.relative_to(cwd)}: {cases} testcases, {skipped} skipped, "
          f"{failures} failures/errors, {invalid} invalid reports")
    if failures or invalid:
        return 1
    if not required:
        return 0
    if expected:
        if expected != observed:
            print(f"ScalaTest suite mismatch: missing={sorted(expected - observed)}, "
                  f"unexpected={sorted(observed - expected)}", file=sys.stderr)
            return 1
        if expected - executed:
            print(f"All reported cases skipped for: {sorted(expected - executed)}")
            return 3  # The worker can run this shim in full, but only if Maven succeeded.
    return int(cases <= skipped or (filecache and not any(
        name.endswith(".FileCacheIntegrationSuite") for name in executed)))


def main():
    """Check the required unit, file-cache and Delta reports for the requested shim and test mode."""
    scala, shim, group, *suites = sys.argv[1:]
    if scala not in ("2.12", "2.13"):
        sys.exit(f"Unsupported Scala version: {scala}")
    cwd = Path.cwd().resolve()
    project = cwd / "scala2.13" if scala == "2.13" else cwd
    module = project / "tests"
    build = module / "target" / f"spark{shim}"
    destination = Path(os.environ["RUNNER_TEMP"]) / "unit-junit" / f"spark{shim}"
    if suites:
        sys.exit(stage(build / "surefire-reports", destination / "selected", expected=set(suites), root=cwd))
    # The entry point preserves the full suite before rerunning just FileCacheIntegrationSuite.
    filecache = group != "ut2"
    delta = (scala, shim, group) == ("2.13", "401", "scala213")
    checks = [("filecache-reports" if delta else "surefire-reports", filecache)]
    if filecache:
        checks.append(("unit-reports", False))
    results = [stage(build / name, destination / name, needs_filecache, root=cwd)
               for name, needs_filecache in checks]
    if delta:
        for spark in ("401", "411"):
            expected = {"org.apache.spark.sql.delta.rapids.DeltaRuntimeShimSuite"}
            if spark == "411":
                expected.add("org.apache.spark.sql.delta.rapids.GpuDeletionVectorWriterSuite")
            results.append(stage(module / "target" / f"spark{spark}" / "surefire-reports",
                                 destination / f"delta-{spark}", expected=expected, root=cwd))
    for name, reports in module_reports(project, shim):
        results.append(stage(reports, destination / "modules" / name, required=False, root=cwd))
    if any(results):
        sys.exit(f"Missing or failed GPU unit-test evidence for Spark {shim} ({group})")


if __name__ == "__main__":
    main()
