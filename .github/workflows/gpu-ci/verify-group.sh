#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
pinned=$(git rev-parse HEAD:thirdparty/parquet-testing)
if [[ "$(git -C thirdparty/parquet-testing rev-parse HEAD)" != "$pinned" ]]; then
  echo "::error::Parquet test data checkout does not match the pinned submodule."
  exit 1
fi
compgen -G 'thirdparty/parquet-testing/data/*.parquet' >/dev/null

suites=$(jq -cn '[env.KIND]')
row=$(jq -ce '
  if .kind == "unit" then {kind, group, scala, shims}
  elif .kind == "integration" then {kind, group, scala, shim, shard}
  else error("Unknown GPU workload kind") end | .arch = env.GPU_ARCH' <<< "$WORKLOAD")
catalog=$(python3 -I .github/workflows/gpu-ci/groups.py "$suites")
exact_catalog=false
if jq -e --argjson row "$row" 'any(.include[]; ({arch: "amd64"} + .) == $row)' <<< "$catalog" >/dev/null; then
  exact_catalog=true
elif ! jq -e --argjson row "$row" '
  $row.kind == "unit" and ($row.shims | type == "array" and length > 0) and
  any(.include[];
    ({arch: "amd64"} + .) as $full |
    ($full | del(.shims)) == ($row | del(.shims)) and
    ($row.shims | length) <= ($full.shims | length) and
    (($row.shims | unique) | length) == ($row.shims | length) and
    all($row.shims[]; . as $s | any($full.shims[]; . == $s))
  )' <<< "$catalog" >/dev/null; then
  echo "::error::Dispatched group does not match the $GPU_ARCH merge catalog or the catalog could not be read."
  exit 1
fi

has_targets=false
if jq -e 'has("targets")' <<< "$WORKLOAD" >/dev/null; then
  has_targets=true
  targets=$(jq -ce 'if (.targets | type == "array" and length > 0 and all(.[]; type == "string"))
    then .targets else error("Expected nonempty suite or case targets") end' <<< "$WORKLOAD")
fi

if [[ $exact_catalog == false || $has_targets == true ]]; then
  expected="$row"
  if [[ $has_targets == true ]]; then
    expected=$(jq -cn --argjson row "$row" --argjson targets "$targets" '$row + {targets: $targets}')
  fi
  if ! python3 -I .github/workflows/gpu-ci/groups.py "$suites" --base "$BASE_SHA" --merge "$MERGE_SHA" |
    jq -e --argjson expected "$expected" 'any(.include[]; ({arch: "amd64"} + .) == $expected)' >/dev/null; then
    echo "::error::Could not verify narrowed group or targets for $GROUP against $BASE_SHA..$MERGE_SHA."
    exit 1
  fi
  if [[ $has_targets == true ]]; then
    printf 'targets=%s\n' "$targets" >> "$GITHUB_OUTPUT"
  fi
fi
