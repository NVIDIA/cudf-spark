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

from conftest import is_databricks_runtime
from spark_session import (
    is_spark_35x,
    is_spark_40x,
    is_spark_41x,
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
# Only the GPU kernel hang uses a parameter-level skip; non-hanging defects are
# checked against their exact observed GPU outcome inside the test body so that
# fixture errors, unexpected CPU fallbacks, or new regressions still fail loudly.
_GPU_SKIP_MARKS = {
    "rle_truncated_varint_header": pytest.mark.skip(
        reason="GPU ParquetChunkedReader hangs indefinitely on truncated RLE varint header; "
               "see https://github.com/NVIDIA/cudf-spark/issues/17613"),
}

_KNOWN_DIRECT_GPU_DEFECTS = {
    "rle_packed_overflowing_group_count": (
        "row_count",
        1024,
        "GPU silently returns rows for oversized RLE/bit-packed group counts; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17613",
    ),
    "rle_packed_group_count_exceeds_bytes": (
        "row_count",
        1024,
        "GPU silently returns rows for oversized RLE/bit-packed group counts; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17613",
    ),
    "rle_run_exceeds_page_value_count": (
        "row_count",
        1024,
        "GPU silently returns rows for RLE runs exceeding page value count; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17613",
    ),
    "delta_length_byte_array_negative_length": (
        "exception",
        "NegativeArraySizeException",
        "GPU does not reject negative DELTA_LENGTH_BYTE_ARRAY lengths during decode; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17615",
    ),
    "delta_length_byte_array_oversized_length": (
        "values",
        [bytearray(b"ab"), bytearray(b"cd")],
        "GPU silently returns rows for oversized DELTA_LENGTH_BYTE_ARRAY lengths; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17615",
    ),
    "plain_int32_truncated_page": (
        "values",
        [1, 2, 0],
        "GPU silently returns rows for truncated PLAIN fixed-width pages; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17614",
    ),
}

_KNOWN_SKIP_GPU_DEFECTS = {
    "skip_plain_int32_short_page": (
        "id_values",
        [(10, 0), (11, 0)],
        "GPU silently returns rows for truncated PLAIN fixed-width pages on skip paths; "
        "see https://github.com/NVIDIA/cudf-spark/issues/17614",
    ),
    "skip_delta_length_byte_array_negative_length": (
        "id_values",
        [(10, bytearray(b"bo")), (11, bytearray(b"khi"))],
        "GPU silently returns corrupted bytes for negative DELTA_LENGTH_BYTE_ARRAY lengths "
        "on skip paths; see https://github.com/NVIDIA/cudf-spark/issues/17615",
    ),
}


def _gpu_case_param(case_name):
    mark = _GPU_SKIP_MARKS.get(case_name)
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

EXPECTED_VALID_SMALL_VALUES = {
    "delta_binary_packed": [99],
    "plain_int32": [99],
    "rle": [True],
    "delta_byte_array": [bytearray(b"s")],
    "delta_length_byte_array": [bytearray(b"s")],
    "plain_binary": [bytearray(b"s")],
}


def _has_spark_parquet_page_hardening():
    version = spark_version_tuple()
    return ((is_spark_35x() and version >= (3, 5, 10))
            or (is_spark_40x() and version >= (4, 0, 5))
            or (is_spark_41x() and version >= (4, 1, 4))
            or version >= (4, 2, 1))


def _has_spark_3510_rle_run_count_hardening():
    return is_spark_35x() and spark_version_tuple() >= (3, 5, 10)


def _fixtures(spark):
    return spark.sparkContext._jvm.com.nvidia.spark.rapids.tests.parquet.MalformedParquetPageFixtures


def _expected_valid_values(case_name):
    for prefix, values in EXPECTED_VALID_PREFIX_VALUES.items():
        if case_name.startswith(prefix):
            return values
    raise AssertionError(f"No expected valid prefix values configured for {case_name}")


def _expected_valid_small_values(case_name):
    for prefix, values in EXPECTED_VALID_SMALL_VALUES.items():
        if case_name.startswith(prefix):
            return values
    raise AssertionError(f"No expected valid small values configured for {case_name}")


def _write_case(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeCase(
        spark._jsparkSession, output_path, case_name))


def _write_valid_file(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeValidFileForCase(
        spark._jsparkSession, output_path, case_name))


def _write_valid_large_file(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeValidLargeFileForCase(
        spark._jsparkSession, output_path, case_name))


def _write_valid_small_file(output_path, case_name):
    with_cpu_session(lambda spark: _fixtures(spark).writeValidSmallFileForCase(
        spark._jsparkSession, output_path, case_name))


def _file_length(file_path):
    return with_cpu_session(lambda spark: _fixtures(spark).fileLength(
        spark._jsparkSession, file_path))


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


def _is_decode_rejection(message):
    return (
        "CudfException" in message
        and "CudfColumnSizeOverflowException" not in message
    )


def _assert_not_timeout_or_fallback(message):
    lower = message.lower()
    assert "exceeded the timeout" not in lower and "cancelled" not in lower, (
        f"GPU read timed out or was cancelled instead of failing fast: {message}")
    assert "Part of the plan is not columnar" not in message, (
        f"GPU Parquet read unexpectedly fell back to CPU: {message}")
    assert (
        "cuda error" not in lower
        and "illegal memory access" not in lower
        and "cudaerror" not in lower
    ), f"GPU Parquet read hit a fatal CUDA runtime error instead of a decode rejection: {message}"


def _assert_gpu_rejects_decode(read_fn, conf, case_name, defect=None, row_count_offset=0):
    """Assert that GPU Parquet decoding itself rejects the malformed page promptly.

    When `defect` is provided, only the exact documented buggy outcome is turned into
    `pytest.xfail(...)`; timeouts, unexpected CPU fallbacks, different exceptions, or
    an unexpected fix still fail the test explicitly.
    """
    try:
        rows = with_gpu_session(read_fn, conf=conf)
    except Exception as exc:
        message = str(exc)
        _assert_not_timeout_or_fallback(message)
        if _is_decode_rejection(message):
            if defect is not None:
                pytest.fail(
                    f"Known GPU defect for {case_name} now fails during decode "
                    f"(appears fixed); remove it from known defects: {message}")
            return
        if defect is not None and defect[0] == "exception" and defect[1] in message:
            pytest.xfail(defect[2])
        raise AssertionError(
            f"Expected Parquet decode failure for {case_name}, got: {message}") from exc

    if defect is not None:
        kind, expected, reason = defect
        if kind == "row_count" and len(rows) == expected + row_count_offset:
            pytest.xfail(reason)
        if kind == "values" and [row["value"] for row in rows] == expected:
            pytest.xfail(reason)
        if kind == "id_values" and [(row["id"], row["value"]) for row in rows] == expected:
            pytest.xfail(reason)
    pytest.fail(
        f"Expected GPU Parquet decode failure for {case_name}, "
        f"but read succeeded with {len(rows)} row(s): {rows[:5]}")


def test_malformed_parquet_page_catalog_complete():
    jvm_cases = with_cpu_session(lambda spark: list(_fixtures(spark).caseNames()))
    jvm_skip_cases = with_cpu_session(lambda spark: list(_fixtures(spark).skipCaseNames()))
    assert sorted(ALL_MALFORMED_CASES) == jvm_cases
    assert sorted(SKIP_CASES) == jvm_skip_cases


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    not _has_spark_parquet_page_hardening(),
    reason="Spark 3.5.10+/4.0.5+/4.1.4+/4.2.1+ introduced strict vectorized Parquet page validation")
@pytest.mark.parametrize("case_name", ALL_MALFORMED_CASES)
def test_cpu_rejects_malformed_parquet_page(spark_tmp_path, case_name):
    if (case_name == "rle_run_exceeds_page_value_count"
            and not _has_spark_3510_rle_run_count_hardening()):
        pytest.skip("Only Spark 3.5.10+ rejects RLE runs exceeding page value count")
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
        conf=_gpu_read_conf(reader_type=reader_type),
        case_name=case_name,
        defect=_KNOWN_DIRECT_GPU_DEFECTS.get(case_name))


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
            v1_enabled_list=v1_enabled_list),
        case_name=case_name,
        defect=_KNOWN_DIRECT_GPU_DEFECTS.get(case_name))


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    not _has_spark_parquet_page_hardening(),
    reason="Spark 3.5.10+/4.0.5+/4.1.4+/4.2.1+ introduced strict vectorized Parquet skip validation")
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
        conf=_gpu_read_conf(reader_type=reader_type, extra=extra),
        case_name=case_name,
        defect=_KNOWN_SKIP_GPU_DEFECTS.get(case_name))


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

    defect = _KNOWN_DIRECT_GPU_DEFECTS.get(case_name)
    expected_valid = _expected_valid_values(case_name)

    if _has_spark_parquet_page_hardening():
        cpu_rows = with_cpu_session(
            lambda spark: spark.read.parquet(data_dir).collect(),
            conf=_cpu_read_conf(
                v1_enabled_list=v1_enabled_list,
                ignore_corrupt_files=True))
        assert [row["value"] for row in cpu_rows] == expected_valid

    try:
        gpu_rows = with_gpu_session(
            lambda spark: spark.read.parquet(data_dir).collect(),
            conf=conf)
    except Exception as exc:
        message = str(exc)
        _assert_not_timeout_or_fallback(message)
        if defect is not None and defect[0] == "exception" and defect[1] in message:
            pytest.xfail(defect[2])
        raise

    if defect is not None:
        kind, expected, reason = defect
        if kind == "row_count" and len(gpu_rows) == expected + len(expected_valid):
            pytest.xfail(reason)
        if [row["value"] for row in gpu_rows] == expected_valid:
            pytest.fail(
                f"Known GPU defect for {case_name} under ignoreCorruptFiles=true "
                "appears fixed; remove it from known defects")

    assert [row["value"] for row in gpu_rows] == expected_valid


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.skipif(
    is_databricks_runtime(),
    reason="Databricks does not support ignoreCorruptFiles")
@pytest.mark.parametrize("v1_enabled_list", V1_ENABLED_LISTS)
@pytest.mark.parametrize("reader_type", READER_TYPES)
@pytest.mark.parametrize("case_name", REPRESENTATIVE_FAMILY_CASE_PARAMS)
def test_ignore_corrupt_files_same_partition_preserves_valid_file_rows(
        spark_tmp_path, case_name, reader_type, v1_enabled_list):
    data_dir = f"{spark_tmp_path}/mixed_same_part_{case_name}_{reader_type}"
    valid_large_path = f"{data_dir}/part-00000-valid-large.parquet"
    malformed_path = f"{data_dir}/part-00001-malformed.parquet"
    valid_small_path = f"{data_dir}/part-00002-valid-small.parquet"
    _write_valid_large_file(valid_large_path, case_name)
    _write_case(malformed_path, case_name)
    _write_valid_small_file(valid_small_path, case_name)

    # FilePartitionShims.splitFiles orders files by byte length descending; straddling
    # the malformed file's length guarantees [valid_large, malformed, valid_small] order
    # within the single partition so PERFILE must advance past the corrupt middle file.
    large_len = _file_length(valid_large_path)
    malformed_len = _file_length(malformed_path)
    small_len = _file_length(valid_small_path)
    assert large_len > malformed_len > small_len, (
        f"Expected valid_large ({large_len}) > malformed ({malformed_len}) > "
        f"valid_small ({small_len}) for {case_name}")

    single_partition_conf = {
        "spark.sql.files.openCostInBytes": "0",
        "spark.sql.files.minPartitionNum": "1",
        "spark.sql.files.maxPartitionNum": "1",
    }
    cpu_conf = _cpu_read_conf(
        v1_enabled_list=v1_enabled_list,
        ignore_corrupt_files=True,
        extra=single_partition_conf)
    assert with_cpu_session(
        lambda spark: spark.read.parquet(data_dir).rdd.getNumPartitions(),
        conf=cpu_conf) == 1

    conf = _gpu_read_conf(
        reader_type=reader_type,
        v1_enabled_list=v1_enabled_list,
        ignore_corrupt_files=True,
        extra={
            "spark.sql.parquet.enableVectorizedReader": "true",
            **single_partition_conf,
        })

    defect = _KNOWN_DIRECT_GPU_DEFECTS.get(case_name)
    expected_valid = sorted(
        _expected_valid_values(case_name) * 4 + _expected_valid_small_values(case_name)
    )
    expect_combine_drop = defect is None and reader_type in ("MULTITHREADED", "COALESCING")

    if _has_spark_parquet_page_hardening():
        cpu_rows = with_cpu_session(
            lambda spark: spark.read.parquet(data_dir).collect(),
            conf=cpu_conf)
        assert sorted(row["value"] for row in cpu_rows) == expected_valid

    try:
        gpu_rows = with_gpu_session(
            lambda spark: spark.read.parquet(data_dir).collect(),
            conf=conf)
    except Exception as exc:
        message = str(exc)
        _assert_not_timeout_or_fallback(message)
        if defect is not None and defect[0] == "exception" and defect[1] in message:
            pytest.xfail(defect[2])
        raise

    if defect is not None:
        kind, expected, reason = defect
        if kind == "row_count" and len(gpu_rows) == expected + len(expected_valid):
            pytest.xfail(reason)
        if sorted(row["value"] for row in gpu_rows) == expected_valid:
            pytest.fail(
                f"Known GPU defect for {case_name} under same-partition ignoreCorruptFiles=true "
                "appears fixed; remove it from known defects")

    if expect_combine_drop:
        if gpu_rows == []:
            pytest.xfail(
                "MULTITHREADED/COALESCING combine mode drops valid file rows in the same "
                "partition under ignoreCorruptFiles=true; "
                "see https://github.com/NVIDIA/cudf-spark/issues/17620")
        if sorted(row["value"] for row in gpu_rows) == expected_valid:
            pytest.fail(
                f"Known combine-mode defect for {case_name} ({reader_type}) under same-partition "
                "ignoreCorruptFiles=true appears fixed; remove the #17620 xfail")

    assert sorted(row["value"] for row in gpu_rows) == expected_valid


@pytest.mark.spark_job_timeout(seconds=READ_TIMEOUT_SECONDS)
@pytest.mark.parametrize(
    "ignore_corrupt_files",
    [
        pytest.param(False, id="raised"),
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                is_databricks_runtime(),
                reason="Databricks does not support ignoreCorruptFiles"),
            id="ignored"),
    ],
)
@pytest.mark.parametrize("reader_type", READER_TYPES)
@pytest.mark.parametrize("case_name", REPRESENTATIVE_FAMILY_CASE_PARAMS)
def test_valid_page_before_malformed_page(
        spark_tmp_path, case_name, reader_type, ignore_corrupt_files):
    data_path = (
        f"{spark_tmp_path}/multipage_{case_name}_{reader_type}_{ignore_corrupt_files}.parquet"
    )
    _write_valid_then_malformed(data_path, case_name)

    expected_valid = _expected_valid_values(case_name)
    defect = _KNOWN_DIRECT_GPU_DEFECTS.get(case_name)

    if not ignore_corrupt_files:
        # With ignoreCorruptFiles=false, GPU must fail fast during decode on the second page.
        _assert_gpu_rejects_decode(
            lambda spark: spark.read.parquet(data_path).collect(),
            conf=_gpu_read_conf(reader_type=reader_type, ignore_corrupt_files=False),
            case_name=case_name,
            defect=defect,
            row_count_offset=len(expected_valid))
        return

    if _has_spark_parquet_page_hardening():
        cpu_rows = with_cpu_session(
            lambda spark: spark.read.parquet(data_path).collect(),
            conf=_cpu_read_conf(
                ignore_corrupt_files=True,
                extra={"spark.sql.parquet.columnarReaderBatchSize": "4"}))
        assert [row["value"] for row in cpu_rows] == expected_valid

    # With ignoreCorruptFiles=true, GPU skips the corrupt single-chunk file at
    # row-group/chunk decode granularity and does not return corrupted rows from
    # the malformed second page.
    try:
        gpu_rows = with_gpu_session(
            lambda spark: spark.read.parquet(data_path).collect(),
            conf=_gpu_read_conf(reader_type=reader_type, ignore_corrupt_files=True))
    except Exception as exc:
        message = str(exc)
        _assert_not_timeout_or_fallback(message)
        if defect is not None and defect[0] == "exception" and defect[1] in message:
            pytest.xfail(defect[2])
        raise

    if defect is not None:
        kind, expected, reason = defect
        if kind == "row_count" and len(gpu_rows) == expected + len(expected_valid):
            pytest.xfail(reason)
        if gpu_rows == []:
            pytest.fail(
                f"Known GPU defect for {case_name} under multi-page ignoreCorruptFiles=true "
                "appears fixed; remove it from known defects")

    assert gpu_rows == []
