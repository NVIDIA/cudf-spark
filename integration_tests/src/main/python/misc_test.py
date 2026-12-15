# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

from data_gen import *
from spark_session import with_gpu_session

import uuid


# GPU uuid function does not guarantee the result is the same as CPU,
# only guarantee it produces unique UUIDs across independent queries
# and reproducible UUIDs when re-evaluating the same DataFrame
def test_uuid():
    num_rows = 2048

    def _gen_uuids(spark):
        return spark.range(num_rows).selectExpr("uuid() as uuid").collect()

    def _verify_unique_and_format(rows):
        uuid_set = set()
        for row in rows:
            # verify uuid, if it's invalid, it will raise ValueError
            parsed = uuid.UUID(row.uuid)
            assert parsed.version == 4
            assert parsed.variant == uuid.RFC_4122
            uuid_set.add(row.uuid)
        assert len(uuid_set) == len(rows), "all the UUIDs should be different"

    # verify uniqueness across two rounds on GPU
    uuids_round1_gpu = with_gpu_session(lambda spark: _gen_uuids(spark))
    uuids_round2_gpu = with_gpu_session(lambda spark: _gen_uuids(spark))
    uuids_gpu = uuids_round1_gpu + uuids_round2_gpu
    assert len(uuids_gpu) == 2 * num_rows
    _verify_unique_and_format(uuids_gpu)


def test_uuid_same_df_retry():
    num_rows = 1024

    def _run(spark):
        df = spark.range(0, num_rows, 1, 4).selectExpr("id", "uuid() as uuid")
        first = df.collect()
        second = df.collect()
        coalesced = df.coalesce(1).collect()
        empty = spark.range(0, 0, 1, 2).selectExpr("uuid() as uuid").collect()
        return first, second, coalesced, empty

    first, second, coalesced, empty = with_gpu_session(_run)
    assert len(first) == num_rows
    assert first == second
    assert sorted(coalesced) == sorted(first)
    assert len(empty) == 0
