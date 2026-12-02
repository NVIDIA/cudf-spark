#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

control=.github/workflows/gpu-ci
evidence=${RUNNER_TEMP:?}/validation-evidence
export SCALA=2.12 GPU_ARCH=amd64 PARALLEL_UT=false REDUCED_IT=false
export GPU_DEADLINE=${GPU_DEADLINE:-$(( $(date +%s) + 100 * 60 ))}
merge=$(git rev-parse HEAD)
jq -e --arg merge "$merge" '.merge == $merge' <<< "${ROUND_PLAN:?}" >/dev/null || {
  echo "Validation plan does not match the checked-out merge $merge" >&2
  exit 1
}

check_junit() {
  python3 -I - "$1" "$2" <<'PY'
import json
import os
from pathlib import Path
import shutil
import sys
from xml.etree import ElementTree as ET

source, output = map(Path, sys.argv[1:])
expected = set(json.loads(os.environ["TARGETS_JSON"]))
unit = os.environ["KIND"] == "unit"
seen = set()
cases = set()
output.mkdir(parents=True, exist_ok=False)
for path in sorted(source.rglob("*.xml")):
    if path.resolve() != path or not path.is_file():
        sys.exit(f"Refusing linked JUnit evidence: {path}")
    relative = path.relative_to(source)
    dest = output / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
for dest in sorted(output.rglob("*.xml")):
    relative = dest.relative_to(output)
    if not (relative.parts[:2] == ("spark330", "selected") if unit
            else len(relative.parts) == 1 and dest.name.startswith("targeted-")):
        sys.exit(f"Unexpected full-workload report: {relative}")
    root = ET.parse(dest).getroot()
    if root.tag not in ("testsuite", "testsuites") or any(
        suite.get(key, "0") != "0" for suite in root.iter("testsuite") for key in ("errors", "failures")
    ):
        sys.exit(f"Invalid or failing JUnit report: {relative}")
    for case in root.iter("testcase"):
        name, case_name = case.attrib["classname"], case.attrib["name"]
        identity = (name, case_name)
        if identity in cases:
            sys.exit(f"Duplicate selected case: {identity}")
        cases.add(identity)
        if not unit:
            name = name.rsplit(".", 1)[-1] + ".py::" + case_name.split("[", 1)[0]
        if any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
            sys.exit(f"Selected case did not pass: {name} / {case.get('name')}")
        seen.add(name)
if seen != expected:
    sys.exit(f"JUnit target mismatch: missing={sorted(expected - seen)}, unexpected={sorted(seen - expected)}")
print(f"{os.environ['GROUP']}: {len(cases)} passing cases; exact targets: {sorted(seen)}")
PY
}

run_round() {
  export KIND=$1 GROUP SHIMS SHARD SPARK_SHIM TARGETS_JSON
  local row source workload_status=0 receipt_status=0
  row=$(jq -ce --arg kind "$KIND" '.[$kind] | select(.kind == $kind and .scala == "2.12" and .arch == "amd64")' <<< "${ROUND_PLAN:?}")
  GROUP=$(jq -er '.group' <<< "$row")
  TARGETS_JSON=$(jq -ce '.targets | select(type == "array" and length == 1 and all(.[]; type == "string"))' <<< "$row")
  case "$KIND:$GROUP" in
    unit:unit-212-2)
      SHIMS=$(jq -ce '.shims | select(length == 1 and .[0].shim == "330")' <<< "$row")
      source="$RUNNER_TEMP/unit-junit"
      ;;
    integration:it-212-2)
      SPARK_SHIM=$(jq -er '.shim | select(. == "330")' <<< "$row")
      SHARD=$(jq -er '.shard' <<< "$row")
      source="$PWD/target/gpu-it-junit/$SCALA-$SHARD"
      ;;
    *) echo "Unexpected validation workload: $KIND/$GROUP" >&2; return 1 ;;
  esac
  [[ ! -e "$source" && ! -L "$source" && ! -e "$evidence/$KIND" ]] || {
    echo "Refusing pre-existing $KIND validation reports" >&2; return 1;
  }
  # Validate the group and pinned test data on the real merge. Targets came from the separate selector experiment.
  WORKLOAD=$(jq -c 'del(.targets)' <<< "$row") bash "$control/verify-group.sh"
  echo "Running $GROUP on Spark 330 with $TARGETS_JSON"
  bash "$control/run-group.sh" || workload_status=$?
  check_junit "$source" "$evidence/$KIND" || receipt_status=$?
  if ((workload_status)); then return "$workload_status"; fi
  return "$receipt_status"
}

if (($# == 0)); then set -- unit integration; fi
for phase in "$@"; do
  run_round "$phase"
done
