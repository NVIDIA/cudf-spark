# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted workspace profiles in fallback order. Workspace details live in the protected environment."""

CLOUD = {"aws2": "aws", "aws": "aws", "azure3": "azure"}


def secret_names():
    """Derive the GitHub secret lookup keys from supported profiles, never from PR input."""
    return {profile: f"DATABRICKS_{profile.upper()}_TOKEN" for profile in CLOUD}
