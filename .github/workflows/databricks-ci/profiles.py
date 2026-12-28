# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted workspace profiles in fallback order. Workspace details live in the protected environment."""

import json
import os

CLOUD = {"aws2": "aws", "aws": "aws", "azure3": "azure"}


def secret_names():
    """Derive the GitHub secret lookup keys from supported profiles, never from PR input."""
    return {profile: f"DATABRICKS_{profile.upper()}_TOKEN" for profile in CLOUD}


if __name__ == "__main__":
    # Check the actual step output before the caller uses it to look up environment secrets.
    if os.environ.get("PROFILE_KEYS") != json.dumps(secret_names(), separators=(",", ":")):
        raise SystemExit("Databricks credential aliases do not match the supported workspace profiles")
