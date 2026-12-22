# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the source of a main-scoped cache warm-up before the Scala matrix starts."""

import json
import os
import re
import subprocess
from urllib.parse import quote


def resolve(source_branch, event_sha, lookup):
    """Use the main event commit, or resolve an exact protected release branch to one commit."""
    branch = source_branch or "main"
    if branch == "main":
        sha = event_sha
    elif re.fullmatch(r"release/[0-9]{2}\.(?:0[1-9]|1[0-2])", branch):
        ref = lookup(branch)
        if ref.get("name") != branch or ref.get("protected") is not True:
            raise ValueError(f"Expected protected upstream branch {branch}")
        sha = ref["commit"]["sha"]
    else:
        raise ValueError("Cache source must be main or release/YY.MM")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Invalid source commit for {branch}")
    return branch, sha


def upstream_branch(branch):
    """Read protection and commit together from the canonical repository, without checking out the input."""
    endpoint = f"repos/NVIDIA/cudf-spark/branches/{quote(branch, safe='')}"
    return json.loads(subprocess.check_output(["gh", "api", endpoint], timeout=30))


if __name__ == "__main__":
    branch, sha = resolve(os.environ["SOURCE_BRANCH"], os.environ["GITHUB_SHA"], upstream_branch)
    print(f"branch={branch}\nsha={sha}")
