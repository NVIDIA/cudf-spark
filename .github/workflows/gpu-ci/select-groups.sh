#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

candidate=${1:?candidate checkout}
base=${2:?base SHA}
merge=${3:?merge SHA}
if [[ ! $base =~ ^[0-9a-f]{40}$ || ! $merge =~ ^[0-9a-f]{40}$ \
      || $(git --no-replace-objects -C "$candidate" rev-parse --verify -q HEAD 2>/dev/null || true) != "$merge" \
      || $(git --no-replace-objects -C "$candidate" rev-parse --verify -q "${merge}^1" 2>/dev/null || true) != "$base" ]]; then
  echo "GPU selection does not match the candidate checkout" >&2
  exit 1
fi
control=$(cd "$(dirname "$0")" && pwd)
catalog=.github/gpu-ci-suites.json
selector="${GITHUB_WORKSPACE:?}/common/workflow-suite-selector/index.js"
# Read the suite catalog from the verified PR merge so PR config updates take effect immediately.
catalog_entry=$(git --no-replace-objects -C "$candidate" ls-tree "$merge" -- "$catalog")
if [[ -z $catalog_entry ]]; then
  echo "Missing $catalog in $merge" >&2
  exit 1
fi
pr_catalog=$(git --no-replace-objects -C "$candidate" show "$merge:$catalog")
jq -e . >/dev/null <<< "$pr_catalog" || {
  echo "Invalid JSON in $merge:$catalog" >&2
  exit 1
}
diff_file=$(mktemp)
trap 'rm -f "$diff_file"' EXIT
fallback=false
# Use both paths of a rename across the verified base..merge diff.
if [[ -f $selector ]] && git --no-replace-objects -C "$candidate" diff --no-renames --no-ext-diff --no-textconv \
    --ignore-submodules=none --name-only -z "$base" "$merge" -- > "$diff_file"; then
  status=0
  suites=$(node -e '
    const fs = require("node:fs");
    let select;
    try {
      select = require(process.argv[1]).selectSuites;
    } catch (err) {
      console.error(err && err.message ? err.message : String(err));
      process.exit(2);
    }
    if (typeof select !== "function") {
      console.error("Path selector does not export selectSuites");
      process.exit(2);
    }
    const paths = fs.readFileSync(0, "utf8").split("\0").filter(Boolean);
    console.log(JSON.stringify(select(paths.map(filename => ({filename})), JSON.parse(process.argv[2]))));
  ' "$selector" "$pr_catalog" < "$diff_file") || status=$?
  if [[ $status -eq 0 ]]; then
    set -- --base "$base" --merge "$merge"
  elif [[ $status -eq 2 ]]; then
    fallback=true
  else
    echo "Suite catalog rejected by path selector for $merge:$catalog" >&2
    exit 1
  fi
else
  fallback=true
fi
if [[ $fallback == true ]]; then
  echo "Could not establish changed-file scope; selecting all enabled GPU suites" >&2
  suites=$(jq -ce '
    .suites | objects | select(length > 0) | to_entries
    | select(all(.[]; (.value | type == "object")
        and (.value.enabled == null or (.value.enabled | type == "boolean"))
        and (.value.enabled != false or ((.value.comment // "") | type == "string" and test("\\S")))))
    | map(select(.value.enabled != false) | .key) | select(length > 0)' <<< "$pr_catalog") || {
    echo "Cannot select fallback GPU suites from $merge:$catalog" >&2
    exit 1
  }
  set --
fi
if [[ $suites == '[]' ]]; then
  echo '{"include":[]}'
else
  python3 -I "$control/groups.py" "$suites" --repo "$candidate" "$@"
fi
