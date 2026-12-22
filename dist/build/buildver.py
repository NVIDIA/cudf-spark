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

"""Spark build-version ordering shared by the Jython and Python dist assemblers."""

import re


def buildver_sort_key(buildver):
    """Compare numeric Spark versions, retaining string order for vendor suffix ties."""
    match = re.match(r'^([0-9])([0-9])([0-9]{1,2})([a-z][a-z0-9]*)?$', buildver)
    if match is None:
        raise ValueError('Spark build version requires three or four digits before an '
                         'optional vendor suffix: %s' % buildver)
    return tuple(int(part) for part in match.groups()[:3]) + (match.group(4) or '',)
