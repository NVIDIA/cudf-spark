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

import pytest

from asserts import assert_gpu_and_cpu_are_equal_collect
from conftest import is_databricks_runtime
from spark_session import (
    is_spark_35x,
    spark_version_tuple,
    with_cpu_session,
    with_gpu_session,
)

# Keep every read bounded so a regression that spins or hangs fails quickly.
READ_TIMEOUT_SECONDS = 60

READER_TYPES = ["PERFILE", "MULTITHREADED", "COALESCING"]
FOOTER_TYPES = ["JAVA", "NATIVE", "AUTO"]
V1_ENABLED_LISTS = [
    pytest.param("parquet", id="v1"),
    pytest.param("", id="v2"),
]

# Full catalog mirroring Spark 3.5.10's four Parquet reader hardening commits:
# - DELTA_BINARY_PACKED header validation (8d5884da95)
# - RLE / bit-packed group count & varint validation (4e61adcec2)
# - SPARK-59352 DELTA_BYTE_ARRAY prefix validation (4368a135fc)
# - SPARK-59812 PLAIN / DELTA byte-array length and skip validation (da88aa1d81)
ALL_MALFORMED_CASES = [
    "delta_binary_packed_oversized_block_size",
    "delta_binary_packed_invalid_miniblock_count",
    "delta_binary_packed_negative_total_count",
    "rle_packed_overflowing_group_count",
    "rle_packed_group_count_exceeds_bytes",
    "rle_run_exceeds_page_value_count",
    "rle_truncated_varint_header",
    "delta_byte_array_oversized_prefix",
    "delta_byte_array_off_by_one_prefix",
    "delta_byte_array_negative_prefix",
    "delta_byte_array_prefix_suffix_count_mismatch",
    "delta_length_byte_array_negative_length",
    "delta_length_byte_array_oversized_length",
    "delta_length_byte_array_fewer_lengths_than_values",
    "plain_binary_negative_length",
    "plain_binary_oversized_length",
    "plain_int32_truncated_page",
]

# Column-index row-range skip cases (SPARK-59812).
SKIP_CASES = [
    "skip_plain_binary_negative_length",
    "skip_plain_int32_short_page",
    "skip_delta_byte_array_oversized_prefix",
    "skip_delta_length_byte_array_negative_length",
]

# Known libcudf Parquet decoder defects isolated into focused tracking bugs.
_GPU_CASE_MARKS = {
    "rle_truncated_varint_header": pytest.mark.skip(
        reason="GPU ParquetChunkedReader hangs indefinitely on truncated RLE varint header; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17613"),
    "rle_packed_overflowing_group_count": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns rows for oversized RLE/bit-packed group counts; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17613"),
    "rle_packed_group_count_exceeds_bytes": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns rows for oversized RLE/bit-packed group counts; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17613"),
    "rle_run_exceeds_page_value_count": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns rows for RLE runs exceeding page value count; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17613"),
    "delta_length_byte_array_negative_length": pytest.mark.xfail(
        strict=True,
        reason="GPU does not reject negative DELTA_LENGTH_BYTE_ARRAY lengths during decode; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17615"),
    "delta_length_byte_array_oversized_length": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns rows for oversized DELTA_LENGTH_BYTE_ARRAY lengths; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17615"),
    "plain_int32_truncated_page": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns rows for truncated PLAIN fixed-width pages; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17614"),
    "skip_plain_int32_short_page": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns rows for truncated PLAIN fixed-width pages on skip paths; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17614"),
    "skip_delta_length_byte_array_negative_length": pytest.mark.xfail(
        strict=True,
        reason="GPU silently returns corrupted bytes for negative DELTA_LENGTH_BYTE_ARRAY lengths "
               "on skip paths; see https://github.com/NVIDIA/cudf-spark/issues/17615"),
}


def _gpu_case_param(case_name):
    mark = _GPU_CASE_MARKS.get(case_name)
    if mark is not None:
        return pytest.param(case_name, marks=mark, id=case_name)
    return pytest.param(case_name, id=case_name)


GPU_MALFORMED_CASE_PARAMS = [_gpu_case_param(c) for c in ALL_MALFORMED_CASES]
GPU_SKIP_CASE_PARAMS = [_gpu_case_param(c) for c in SKIP_CASES]

# Bounded representative subset covering every encoding family plus confirmed
# ignoreCorruptFiles defect paths.
REPRESENTATIVE_FAMILY_CASE_PARAMS = [
    _gpu_case_param("delta_binary_packed_oversized_block_size"),
    _gpu_case_param("rle_packed_overflowing_group_count"),
    _gpu_case_param("delta_byte_array_oversized_prefix"),
    _gpu_case_param("delta_length_byte_array_fewer_lengths_than_values"),
    _gpu_case_param("delta_length_byte_array_negative_length"),
    _gpu_case_param("plain_binary_negative_length"),
]

EXPECTED_VALID_PREFIX_VALUES = {
    "delta_binary_packed": [10, 20, 30, 40],
    "plain_int32": [10, 20, 30, 40],
    "rle": [True, False, True, False],
    "delta_byte_array": [bytearray(b"v0"), bytearray(b"v1"), bytearray(b"v2"), bytearray(b"v3")],
    "delta_length_byte_array": [
        bytearray(b"v0"), bytearray(b"v1"), bytearray(b"v2"), bytearray(b"v3")],
    "plain_binary": [bytearray(b"v0"), bytearray(b"v1"), bytearray(b"v2"), bytearray(b"v3")],
}


def _has_spark_3510_parquet_hardening():
    return is_spark_35x() and spark_version_tuple() >= (3, 5, 10)


def _fixtures(spark):
    return spark.sparkContext._jvm.com.nvidia.spark.rapids.tests.parquet.MalformedParquetPageFixtures


def _expected_valid_values(case_name):
    for prefix, values in EXPECTED_VALID_PREFIX_VALUES.items():
        if case_name.startswith(prefix):
            return values
    raise AssertionError(f"No expected valid prefix values configured for {case_name}")


def _write_case(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeCase(
        spark._jsparkSession, output_path, case_name))


def _write_valid_file(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeValidFileForCase(
        spark._jsparkSession, output_path, case_name))


def _write_valid_then_malformed(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeValidThenMalformedCase(
        spark._jsparkSession, output_path, case_name))


def _write_skip_case(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeSkipCase(
        spark._jsparkSession, output_path, case_name))


def _gpu_read_conf(
        reader_type="PERFILE",
        footer_type="AUTO",
        v1_enabled_list="parquet",
        ignore_corrupt_files=False,
        extra=None):
    conf = {
        "spark.cudf.sql.format.parquet.reader.type": reader_type,
        "spark.cudf.sql.format.parquet.reader.footer.type": footer_type,
        "spark.sql.sources.useV1SourceList": v1_enabled_list,
        "spark.sql.files.ignoreCorruptFiles": str(ignore_corrupt_files).lower(),
    }
    if extra:
        conf.update(extra)
    return conf


def _cpu_read_conf(v1_enabled_list="parquet", ignore_corrupt_files=False, extra=None):
    conf = {
        "spark.sql.parquet.enableVectorizedReader": "true",
        "spark.sql.sources.useV1SourceList": v1_enabled_list,
        "spark.sql.files.ignoreCorruptFiles": str(ignore_corrupt_files).lower(),
    }
    if extra:
        conf.update(extra)
    return conf


def _assert_gpu_rejects_decode(read_fn, conf):
    """Assert that GPU Parquet decoding itself rejects the malformed page promptly."""
    with pytest.raises(Exception) as exc_info:
        with_gpu_session(read_fn, conf=conf)
    message = str(exc_info.value)
    assert "exceeded the timeout" not in message and "cancelled" not in message.lower(), (
        f"GPU read timed out or was cancelled instead of failing fast: {message}")
    assert (
        "CudfException" in message
        or "ParquetDecodingException" in message
        or "Error when processing path" in message
    ), f"Expected Parquet decode failure, got downstream exception: {message}"


def test_malformed_parquet_page_catalog_complete():
    jvm_cases = with_cpu_session(lambda spark: list(_fixtures(spark).caseNames()))
    jvm_skip_cases = with_cpu_session(lambda spark: list(_fixtures(spark).skipCaseNames()))
    assert sorted(ALL_MALFORMED_CASES) == jvm_cases
    assert sorted(SKIP_CASES) == jvm_skip_cases


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    not _has_spark_3510_parquet_hardening(),
    reason="Spark 3.5.10 introduced strict vectorized Parquet page validation")
@pytest.mark.parametrize("case_name", ALL_MALFORMED_CASES)
def test_cpu_rejects_malformed_parquet_page(spark_tmp_path, case_name):
    data_path = f"{spark_tmp_path}/{case_name}.parquet"
    _write_case(data_path, case_name)
    with pytest.raises(Exception, match="ParquetDecodingException"):
        with_cpu_session(
            lambda spark: spark.read.parquet(data_path).collect(),
            conf=_cpu_read_conf())


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.parametrize("reader_type", READER_TYPES)
@pytest.mark.parametrize("case_name", GPU_MALFORMED_CASE_PARAMS)
def test_gpu_rejects_malformed_parquet_page_across_readers(
        spark_tmp_path, case_name, reader_type):
    data_path = f"{spark_tmp_path}/{case_name}_{reader_type}.parquet"
    _write_case(data_path, case_name)
    _assert_gpu_rejects_decode(
        lambda spark: spark.read.parquet(data_path).collect(),
        conf=_gpu_read_conf(reader_type=reader_type))


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.parametrize("footer_type", FOOTER_TYPES)
@pytest.mark.parametrize("v1_enabled_list", V1_ENABLED_LISTS)
@pytest.mark.parametrize("case_name", REPRESENTATIVE_FAMILY_CASE_PARAMS)
def test_gpu_rejects_malformed_parquet_page_v1_v2_and_footer(
        spark_tmp_path, case_name, v1_enabled_list, footer_type):
    data_path = f"{spark_tmp_path}/{case_name}_{footer_type}.parquet"
    _write_case(data_path, case_name)
    _assert_gpu_rejects_decode(
        lambda spark: spark.read.parquet(data_path).collect(),
        conf=_gpu_read_conf(
            reader_type="PERFILE",
            footer_type=footer_type,
            v1_enabled_list=v1_enabled_list))


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    not _has_spark_3510_parquet_hardening(),
    reason="Spark 3.5.10 introduced strict vectorized Parquet skip validation")
@pytest.mark.parametrize("case_name", SKIP_CASES)
def test_cpu_rejects_malformed_parquet_skip_path(spark_tmp_path, case_name):
    data_path = f"{spark_tmp_path}/{case_name}.parquet"
    _write_skip_case(data_path, case_name)
    extra = {
        "spark.sql.parquet.filterPushdown": "true",
        "spark.hadoop.parquet.filter.columnindex.enabled": "true",
    }
    with pytest.raises(Exception, match="ParquetDecodingException"):
        with_cpu_session(
            lambda spark: spark.read.parquet(data_path).filter("id >= 10").collect(),
            conf=_cpu_read_conf(extra=extra))


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.parametrize("reader_type", READER_TYPES)
@pytest.mark.parametrize("case_name", GPU_SKIP_CASE_PARAMS)
def test_gpu_rejects_malformed_parquet_skip_path(spark_tmp_path, case_name, reader_type):
    data_path = f"{spark_tmp_path}/{case_name}_{reader_type}.parquet"
    _write_skip_case(data_path, case_name)
    extra = {
        "spark.sql.parquet.filterPushdown": "true",
        "spark.hadoop.parquet.filter.columnindex.enabled": "true",
    }
    _assert_gpu_rejects_decode(
        lambda spark: spark.read.parquet(data_path).filter("id >= 10").collect(),
        conf=_gpu_read_conf(reader_type=reader_type, extra=extra))


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="Databricks does not support ignoreCorruptFiles")
@pytest.mark.parametrize("v1_enabled_list", V1_ENABLED_LISTS)
@pytest.mark.parametrize("reader_type", READER_TYPES)
@pytest.mark.parametrize("case_name", REPRESENTATIVE_FAMILY_CASE_PARAMS)
def test_ignore_corrupt_files_preserves_valid_file_rows(
        spark_tmp_path, case_name, reader_type, v1_enabled_list):
    data_dir = f"{spark_tmp_path}/mixed_{case_name}_{reader_type}"
    _write_valid_file(f"{data_dir}/part-00000-valid.parquet", case_name)
    _write_case(f"{data_dir}/part-00001-malformed.parquet", case_name)

    conf = _gpu_read_conf(
        reader_type=reader_type,
        v1_enabled_list=v1_enabled_list,
        ignore_corrupt_files=True,
        extra={"spark.sql.parquet.enableVectorizedReader": "true"})

    if _has_spark_3510_parquet_hardening():
        assert_gpu_and_cpu_are_equal_collect(
            lambda spark: spark.read.parquet(data_dir),
            conf=conf)

    gpu_rows = with_gpu_session(
        lambda spark: spark.read.parquet(data_dir).collect(),
        conf=conf)
    assert [row["value"] for row in gpu_rows] == _expected_valid_values(case_name)


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="Databricks does not support ignoreCorruptFiles")
@pytest.mark.parametrize("reader_type", READER_TYPES)
@pytest.mark.parametrize("case_name", REPRESENTATIVE_FAMILY_CASE_PARAMS)
def test_valid_page_before_malformed_page(spark_tmp_path, case_name, reader_type):
    data_path = f"{spark_tmp_path}/multipage_{case_name}_{reader_type}.parquet"
    _write_valid_then_malformed(data_path, case_name)

    # With ignoreCorruptFiles=false, GPU must fail fast during decode on the second page.
    _assert_gpu_rejects_decode(
        lambda spark: spark.read.parquet(data_path).collect(),
        conf=_gpu_read_conf(reader_type=reader_type, ignore_corrupt_files=False))

    # With ignoreCorruptFiles=true, GPU skips the corrupt file at row-group/chunk decode
    # granularity and does not return corrupted rows from the malformed second page.
    gpu_rows = with_gpu_session(
        lambda spark: spark.read.parquet(data_path).collect(),
        conf=_gpu_read_conf(reader_type=reader_type, ignore_corrupt_files=True))
    assert gpu_rows == []

    if _has_spark_3510_parquet_hardening():
        cpu_rows = with_cpu_session(
            lambda spark: spark.read.parquet(data_path).collect(),
            conf=_cpu_read_conf(
                ignore_corrupt_files=True,
                extra={"spark.sql.parquet.columnarReaderBatchSize": "4"}))
        assert [row["value"] for row in cpu_rows] == _expected_valid_values(case_name)
