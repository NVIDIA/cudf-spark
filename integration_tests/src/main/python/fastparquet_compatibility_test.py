# Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

from typing import Callable

import numpy as np
import pandas as pd
import pytest
from pyspark.sql import DataFrame, SparkSession

from asserts import assert_gpu_and_cpu_are_equal_collect
from data_gen import *
from fastparquet_utils import get_fastparquet_result_canonicalizer
from parquet_test_utils import copy_from_local
from spark_session import (
    is_before_spark_340,
    is_spark_35x,
    spark_version_tuple,
    with_cpu_session,
    with_gpu_session,
)


def fastparquet_unavailable():
    """
    Checks whether the `fastparquet` module is unavailable. Helps skip fastparquet tests.
    :return: True, if fastparquet is not available. Else, False.
    """
    try:
        import fastparquet
        return False
    except ImportError:
        return True


def pandas_to_spark_preserving_nan(
        spark: SparkSession, pandas_df: pd.DataFrame) -> DataFrame:
    """Create a Spark DataFrame without treating non-nullable floating-point NaNs as nulls.

    Databricks converts NaNs to nulls when it converts a pandas DataFrame directly.
    Infer the same schema from pandas, but pass explicit rows through Spark's schema-aware
    conversion instead of passing the pandas DataFrame directly. Top-level numpy scalars
    are materialized as Python values; nested struct dictionaries can retain numpy scalars
    because the row conversion path, unlike DBR's pandas conversion path, preserves NaN.

    This conversion is only safe for non-nullable data because pandas represents both
    floating-point NaNs and Parquet nulls as NaN.
    """
    schema = spark.createDataFrame(pandas_df).schema
    rows = [
        tuple(value.item() if isinstance(value, np.generic) else value for value in row)
        for row in pandas_df.itertuples(index=False, name=None)
    ]
    return spark.createDataFrame(rows, schema=schema)


def _is_fully_non_nullable(data_gen: DataGen) -> bool:
    """Whether data_gen and every nested struct field are non-nullable."""
    if isinstance(data_gen, StructGen):
        return (not data_gen.nullable and
                all(_is_fully_non_nullable(child) for _, child in data_gen.children))
    return not data_gen.nullable


def _contains_nan_capable_float(data_gen: DataGen) -> bool:
    """Whether data_gen contains a FloatGen or DoubleGen through nested structs."""
    return (isinstance(data_gen, (FloatGen, DoubleGen)) or
            (isinstance(data_gen, StructGen) and
             any(_contains_nan_capable_float(child) for _, child in data_gen.children)))


def needs_nan_preserving_conversion(data_gen: DataGen) -> bool:
    """Whether data_gen is fully non-nullable and contains a NaN-capable float."""
    return _is_fully_non_nullable(data_gen) and _contains_nan_capable_float(data_gen)


@pytest.mark.parametrize("data_gen", [
    pytest.param(FloatGen(nullable=True), id="nullable-float"),
    pytest.param(IntegerGen(nullable=False), id="non-float"),
    pytest.param(
        StructGen([
            ("direct", FloatGen(nullable=False)),
            ("nested", StructGen([
                ("value", DoubleGen(nullable=True)),
            ], nullable=False)),
        ], nullable=False),
        id="nullable-nested-float-with-direct-float"),
])
def test_needs_nan_preserving_conversion_rejects_unsafe_data_gen(data_gen):
    assert not needs_nan_preserving_conversion(data_gen)


rebase_write_corrected_conf = {
    'spark.sql.parquet.datetimeRebaseModeInWrite': 'CORRECTED',
    'spark.sql.parquet.int96RebaseModeInWrite': 'CORRECTED'
}

legacy_fastparquet_valid_row_count = 2047
malformed_legacy_fastparquet_row_count = 2048

pandas_min_date = date(year=1677, month=9, day=22)   # Pandas.Timestamp.min, rounded up.
pandas_max_date = date(year=2262, month=4, day=11)   # Pandas.Timestamp.max, rounded down.
pandas_min_datetime = datetime(1677, 9, 21, 00, 12, 44, 0,
                               tzinfo=timezone.utc)  # Pandas.Timestamp.min, rounded up.
pandas_max_datetime = datetime(2262, 4, 11, 23, 47, 16, 0,
                               tzinfo=timezone.utc)  # Pandas.Timestamp.max, rounded down.


def copy_to_local(spark, hdfs_source, local_target):
    """
    Copies contents of hdfs_source to local_target.
    """
    sc = spark.sparkContext
    Path = sc._jvm.org.apache.hadoop.fs.Path
    config = sc._jsc.hadoopConfiguration()
    fs = sc._jvm.org.apache.hadoop.fs.FileSystem.get(config)
    fs.copyToLocalFile(Path(hdfs_source), Path(local_target))


def delete_local_directory(local_path):
    """
    Removes specified directory on local filesystem, along with all its contents.
    :param local_path: String path on local filesystem
    """
    print("Removing " + local_path)
    # Clean up local data path.
    if os.path.exists(path=local_path):
        try:
            import shutil
            shutil.rmtree(path=local_path)
        except OSError:
            print("Could not clean up local files in {}".format(local_path))


def read_parquet(
        data_path: str,
        local_data_path: str,
        preserve_nans: bool = False) -> Callable[[SparkSession], DataFrame]:
    """
    (Fetches a function that) Reads Parquet from the specified `data_path`.
    If the plugin is enabled, the read is done via Spark APIs, through the plugin.
    If the plugin is disabled, the data is copied to local_data_path, and read via `fastparquet`.
    :param data_path: Location of the (single) Parquet input file.
    :param local_data_path: Location of the Parquet input, on the local filesystem.
    :param preserve_nans: Use schema-backed row conversion for fully non-nullable,
        NaN-capable data so the CPU/reference path preserves floating-point NaNs.
    :return: A function that reads Parquet, via the plugin or `fastparquet`.
    """

    def read_with_fastparquet_or_plugin(spark: SparkSession) -> DataFrame:
        import fastparquet
        plugin_enabled = spark.conf.get("spark.rapids.sql.enabled", "false") == "true"
        if plugin_enabled:
            return spark.read.parquet(data_path)
        else:
            copy_to_local(spark, data_path, local_data_path)
            df = fastparquet.ParquetFile(local_data_path).to_pandas()
            if preserve_nans:
                return pandas_to_spark_preserving_nan(spark, df)
            return spark.createDataFrame(df)

    return read_with_fastparquet_or_plugin


@pytest.mark.skipif(condition=fastparquet_unavailable(),
                    reason="fastparquet is required for testing fastparquet compatibility")
@pytest.mark.skipif(condition=is_before_spark_340(),
                    reason="spark.createDataFrame(pandasDF) fails with prior versions of Spark: "
                           "\"AttributeError: 'DataFrame' object has no attribute 'iteritems'. "
                           "Did you mean: 'isetitem'?\"")
@pytest.mark.parametrize('data_gen', [
    ByteGen(nullable=False),
    ShortGen(nullable=False),
    IntegerGen(nullable=False),
    pytest.param(IntegerGen(nullable=True),
                 marks=pytest.mark.xfail(reason="Nullables cause merge errors, when converting to Spark dataframe")),
    LongGen(nullable=False),
    FloatGen(nullable=False),
    DoubleGen(nullable=False),
    StringGen(nullable=False),
    pytest.param(DecimalGen(nullable=False),
                 marks=pytest.mark.xfail(reason="fastparquet reads Decimal columns as Float, as per "
                                                "https://fastparquet.readthedocs.io/en/latest/details.html#data-types")),
    pytest.param(DateGen(nullable=False,
                         start=pandas_min_date,
                         end=pandas_max_date),
                 marks=pytest.mark.xfail(reason="fastparquet reads dates as timestamps.")),
    pytest.param(DateGen(nullable=False),
                 marks=pytest.mark.xfail(reason="fastparquet reads far future dates (e.g. year=8705) incorrectly.")),
    pytest.param(TimestampGen(nullable=False,
                              start=pandas_min_datetime,
                              end=pandas_max_datetime),
                 marks=pytest.mark.skipif(condition=is_not_utc(),
                                          reason="fastparquet interprets timestamps in UTC timezone, regardless "
                                                 "of timezone settings")),  # Vanilla case.
    pytest.param(TimestampGen(nullable=False,
                              start=pandas_min_datetime,
                              end=pandas_max_datetime),
                 marks=pytest.mark.xfail(reason="fastparquet reads timestamps preceding 1900 incorrectly.")),
    pytest.param(
        ArrayGen(child_gen=IntegerGen(nullable=False), nullable=False),
        marks=pytest.mark.xfail(reason="Conversion from Pandas dataframe (read with fastparquet) to Spark dataframe "
                                       "fails: \"Unable to infer the type of the field a\".")),

    StructGen(children=[("first", IntegerGen(nullable=False)),
                        ("second", FloatGen(nullable=False))], nullable=False),
], ids=idfn)
def test_reading_file_written_by_spark_cpu(data_gen, spark_tmp_path):
    """
    This test writes data_gen output to Parquet via Apache Spark, then verifies that fastparquet and the RAPIDS
    plugin read the data identically.
    There are xfails here because of limitations in converting Spark dataframes to Pandas, if they contain nulls,
    as well as limitations in fastparquet's handling of Dates, Timestamps, Decimals, etc.
    """
    data_path = spark_tmp_path + "/FASTPARQUET_SINGLE_COLUMN_INPUT"
    local_base_path = (spark_tmp_path + "_local")
    local_data_path = local_base_path + "/FASTPARQUET_SINGLE_COLUMN_INPUT"
    gen = StructGen([('a', data_gen)], nullable=False)
    # Write data with CPU session.
    with_cpu_session(
        # Single output file, to avoid differences in order of file reads.
        lambda spark: gen_df(spark, gen, 2048).repartition(1).write.mode('overwrite').parquet(data_path),
        conf=rebase_write_corrected_conf
    )

    try:
        # Read Parquet with CPU (fastparquet) and GPU (plugin), and compare records.
        assert_gpu_and_cpu_are_equal_collect(read_parquet(
            data_path, local_data_path, needs_nan_preserving_conversion(data_gen)),
                                             result_canonicalize_func_before_compare=get_fastparquet_result_canonicalizer())
    finally:
        # Clean up local copy of data.
        delete_local_directory(local_base_path)


@pytest.mark.skipif(condition=fastparquet_unavailable(),
                    reason="fastparquet is required for testing fastparquet compatibility")
@pytest.mark.skipif(condition=is_before_spark_340(),
                    reason="spark.createDataFrame(pandasDF) fails with prior versions of Spark: "
                           "\"AttributeError: 'DataFrame' object has no attribute 'iteritems'. "
                           "Did you mean: 'isetitem'?\"")
@pytest.mark.parametrize('column_gen', [
    ByteGen(nullable=False),
    ShortGen(nullable=False),
    IntegerGen(nullable=False),
    pytest.param(IntegerGen(nullable=True),
                 marks=pytest.mark.xfail(reason="Nullables cause merge errors, when converting to Spark dataframe")),
    LongGen(nullable=False),
    pytest.param(LongGen(nullable=True),
                 marks=pytest.mark.xfail(reason="Nullables cause merge errors, when converting to Spark dataframe")),
    FloatGen(nullable=False),
    DoubleGen(nullable=False),
    StringGen(nullable=False),
    pytest.param(DecimalGen(nullable=False),
                 marks=pytest.mark.xfail(reason="fastparquet reads Decimal columns as Float, as per "
                                                "https://fastparquet.readthedocs.io/en/latest/details.html#data-types")),
    pytest.param(DateGen(nullable=False,
                         start=pandas_min_date,
                         end=pandas_max_date),
                 marks=pytest.mark.xfail(reason="fastparquet reads dates as timestamps.")),
    pytest.param(DateGen(nullable=False),
                 marks=pytest.mark.xfail(reason="fastparquet reads far future dates (e.g. year=8705) incorrectly.")),
    pytest.param(TimestampGen(nullable=False,
                              start=pandas_min_datetime,
                              end=pandas_max_datetime),
                 marks=pytest.mark.skipif(condition=is_not_utc(),
                                          reason="fastparquet interprets timestamps in UTC timezone, regardless "
                                                 "of timezone settings")),  # Vanilla case.
    pytest.param(TimestampGen(nullable=False,
                              start=datetime(1, 1, 1, tzinfo=timezone.utc),
                              end=pandas_min_datetime),
                 marks=pytest.mark.xfail(reason="fastparquet reads timestamps preceding 1900 incorrectly.")),
], ids=idfn)
def test_reading_file_written_with_gpu(spark_tmp_path, column_gen):
    """
    This test writes the data-gen output to file via the RAPIDS plugin, then checks that the data is read identically
    via fastparquet and Spark.
    There are xfails here because of fastparquet limitations in handling Decimal, Timestamps, Dates, etc.
    """
    data_path = spark_tmp_path + "/FASTPARQUET_TEST_GPU_WRITE_PATH"
    local_base_path = (spark_tmp_path + "_local")
    local_data_path = local_base_path + "/FASTPARQUET_SINGLE_COLUMN_INPUT"

    gen = StructGen([('a', column_gen),
                     ('part', IntegerGen(nullable=False))
                     ], nullable=False)

    # Disable AQE temporarily until https://github.com/NVIDIA/spark-rapids/issues/14319 is resolved.
    conf = copy_and_update(rebase_write_corrected_conf, {'spark.sql.adaptive.enabled': 'false'})

    # Write data out with Spark RAPIDS plugin.
    with_gpu_session(
        lambda spark: gen_df(spark, gen, 2048).repartition(1).write.mode('overwrite').parquet(data_path),
        conf=conf
    )

    try:
        # For now, this compares the results of reading back the GPU-written data, via fastparquet and GPU.
        assert_gpu_and_cpu_are_equal_collect(read_parquet(
            data_path=data_path,
            local_data_path=local_data_path,
            preserve_nans=needs_nan_preserving_conversion(column_gen)),
                                             conf=conf,
                                             result_canonicalize_func_before_compare=
                                             get_fastparquet_result_canonicalizer())
    finally:
        # Clean up local copy of data.
        delete_local_directory(local_base_path)


@pytest.mark.skipif(condition=fastparquet_unavailable(),
                    reason="fastparquet is required for testing fastparquet compatibility")
@pytest.mark.parametrize('column_gen', [
    ByteGen(nullable=False),
    ByteGen(nullable=True),
    ShortGen(nullable=False),
    ShortGen(nullable=True),
    IntegerGen(nullable=False),
    IntegerGen(nullable=True),
    LongGen(nullable=False),
    LongGen(nullable=True),
    FloatGen(nullable=False),
    FloatGen(nullable=True),
    DoubleGen(nullable=False),
    DoubleGen(nullable=True),
    DecimalGen(nullable=False),
    DecimalGen(nullable=True),
    StringGen(nullable=False),
    StringGen(nullable=True),
    pytest.param(
        DateGen(nullable=False,
                start=pandas_min_date,
                end=pandas_max_date),
        marks=pytest.mark.xfail(reason="spark_df.toPandas() problem: Dates generated in Spark can't be written "
                                       "with fastparquet, because the dtype/encoding cannot be deduced. "
                                       "This test has a workaround in test_reading_file_rewritten_with_fastparquet.")),
    pytest.param(
        TimestampGen(nullable=False),
        marks=pytest.mark.xfail(reason="Old timestamps are out of bounds for Pandas. E.g.:  "
                                       "\"pandas._libs.tslibs.np_datetime.OutOfBoundsDatetime: Out of bounds "
                                       "nanosecond timestamp: 740-07-19 18:09:56\"."
                                       "This test has a workaround in test_reading_file_rewritten_with_fastparquet.")),
    pytest.param(
        TimestampGen(nullable=False,
                     start=pandas_min_datetime,
                     end=pandas_max_datetime),
        marks=pytest.mark.xfail(reason="spark_df.toPandas() problem: Timestamps in Spark can't be "
                                       "converted to pandas, because of type errors. The error states: "
                                       "\"TypeError: Casting to unit-less dtype 'datetime64' is not supported. "
                                       "Pass e.g. 'datetime64[ns]' instead.\" This test has a workaround in "
                                       "test_reading_file_rewritten_with_fastparquet.")),
    ArrayGen(IntegerGen(nullable=False), nullable=False),
], ids=idfn)
def test_reading_file_written_with_fastparquet(column_gen, spark_tmp_path):
    """
    This test writes data-gen output with fastparquet, and checks that both Apache Spark and the RAPIDS plugin
    read the written data correctly.
    Fastparquet serializes array inputs as JSON byte arrays, so those cases compare the resulting
    string values rather than native Parquet arrays.
    """
    suffix = "/FASTPARQUET_WRITE_PATH"
    data_path = spark_tmp_path + suffix
    local_base_path = (spark_tmp_path + "_local")
    local_data_path = local_base_path + suffix

    def write_with_fastparquet(spark, data_gen):
        import fastparquet
        #  TODO: (future) Compression settings?
        # Fastparquet releases before 2026.9.0 can emit an extra definition-level
        # group when a nullable page's value count is divisible by eight. Keep this
        # legacy-writer coverage on a valid page; the malformed page is tested below.
        dataframe = gen_df(spark, data_gen, legacy_fastparquet_valid_row_count)
        os.makedirs(name=local_base_path, exist_ok=True)
        pandas_df = dataframe.toPandas()
        if isinstance(column_gen, StringGen):
            # Fastparquet 2024.5.0 does not recognize pandas 3's inferred str dtype.
            pandas_df['a'] = pandas_df['a'].astype(object)
        elif isinstance(column_gen, ArrayGen):
            # Arrow-backed toPandas returns ndarrays, while Fastparquet's JSON encoder
            # accepts Python lists. Preserve the array values across either conversion path.
            pandas_df['a'] = pandas_df['a'].map(
                lambda value: value.tolist() if isinstance(value, np.ndarray) else value)
        fastparquet.write(local_data_path, pandas_df)
        try:
            # Copy out to cluster's filesystem (possibly HDFS).
            copy_from_local(spark=spark, local_source=local_data_path, hdfs_target=data_path)
        finally:
            # Remove local copy.
            delete_local_directory(local_path=local_base_path)


    gen = StructGen([('a', column_gen),
                     ('part', IntegerGen(nullable=False))
                     ], nullable=False)
    # Write data with CPU session.
    with_cpu_session(
        lambda spark: write_with_fastparquet(spark, gen)
    )
    # Read Parquet with CPU (Apache Spark) and GPU (plugin), and compare records.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(data_path),
        rebase_write_corrected_conf)


def malformed_legacy_fastparquet_read(std_input_path, ignore_corrupt_files):
    # The fixture was written with fastparquet 2024.5.0's default fastparquet.write:
    # a[i] = float(i) for 2,048 rows, with a[i] = NaN when i % 10 == 0.
    data_path = (
        std_input_path +
        "/fastparquet-2024.5.0-nullable-double-2048.parquet"
    )
    conf = copy_and_update(
        rebase_write_corrected_conf,
        {
            "spark.sql.files.ignoreCorruptFiles": str(ignore_corrupt_files).lower(),
            "spark.sql.parquet.enableVectorizedReader": "true",
        },
    )
    return lambda spark: spark.read.parquet(data_path).collect(), conf


@pytest.mark.skipif(
    not (is_spark_35x() and spark_version_tuple() >= (3, 5, 10)),
    reason="Spark 3.5.10 introduced strict bit-packed group validation")
@pytest.mark.parametrize("ignore_corrupt_files", [False, True], ids=["raised", "ignored"])
def test_cpu_reading_malformed_file_written_with_legacy_fastparquet(
        std_input_path, ignore_corrupt_files):
    """Verify that the CPU vectorized reader rejects or ignores the malformed page."""
    read, conf = malformed_legacy_fastparquet_read(std_input_path, ignore_corrupt_files)
    if ignore_corrupt_files:
        assert with_cpu_session(read, conf=conf) == []
    else:
        with pytest.raises(Exception, match="ParquetDecodingException"):
            with_cpu_session(read, conf=conf)


@pytest.mark.skipif(
    not (is_spark_35x() and spark_version_tuple() >= (3, 5, 10)),
    reason="Spark 3.5.10 introduced strict bit-packed group validation")
@pytest.mark.parametrize("ignore_corrupt_files", [False, True], ids=["raised", "ignored"])
def test_gpu_reading_malformed_file_matches_cpu(
        std_input_path, ignore_corrupt_files):
    """Accept only the known mismatch where GPU returns every malformed-file row."""
    read, conf = malformed_legacy_fastparquet_read(std_input_path, ignore_corrupt_files)
    try:
        gpu_rows = with_gpu_session(read, conf=conf)
    except Exception as error:
        if not ignore_corrupt_files and "ParquetDecodingException" in str(error):
            return
        raise

    if ignore_corrupt_files and gpu_rows == []:
        return
    assert len(gpu_rows) == malformed_legacy_fastparquet_row_count
    pytest.xfail("GPU returns the malformed file's rows; see issue #17333")


@pytest.mark.skipif(condition=fastparquet_unavailable(),
                    reason="fastparquet is required for testing fastparquet compatibility")
@pytest.mark.parametrize('column_gen, time_format', [
    pytest.param(
        DateGen(nullable=False,
                 start=pandas_min_date,
                 end=pandas_max_date), 'int64',
        marks=pytest.mark.xfail(reason="Apache Spark and the plugin both have problems reading dates written via "
                                       "fastparquet, if written in int64: "
                                       "\"Illegal Parquet type: INT64 (TIMESTAMP(NANOS,false)).\"")),
    pytest.param(
        DateGen(nullable=False), 'int96',
        marks=pytest.mark.xfail(reason="fastparquet does not support int96RebaseModeInWrite, for dates before "
                                       "1582-10-15 or timestamps before 1900-01-01T00:00:00Z. "
                                       "This messes up reads from Apache Spark and the plugin.")),
    (DateGen(nullable=False,
             start=date(year=2000, month=1, day=1),
             end=date(year=2020, month=12, day=31)), 'int96'),
    (DateGen(nullable=True,
            start=date(year=2000, month=1, day=1),
            end=date(year=2020, month=12, day=31)), 'int96'),
    pytest.param(
        TimestampGen(nullable=False,
            start=datetime(2000, 1, 1, tzinfo=timezone.utc),
            end=datetime(2200, 12, 31, tzinfo=timezone.utc)), 'int64',
        marks=pytest.mark.xfail(reason="Apache Spark and the plugin both have problems reading timestamps written via "
                                       "fastparquet, if written in int64: "
                                       "\"Illegal Parquet type: INT64 (TIMESTAMP(NANOS,false)).\"")),
    (TimestampGen(nullable=False,
                 start=datetime(2000, 1, 1, tzinfo=timezone.utc),
                 end=datetime(2200, 12, 31, tzinfo=timezone.utc)), 'int96'),
    (TimestampGen(nullable=True,
                  start=datetime(2000, 1, 1, tzinfo=timezone.utc),
                  end=datetime(2200, 12, 31, tzinfo=timezone.utc)), 'int96'),
    pytest.param(
        TimestampGen(nullable=False), 'int96',
        marks=pytest.mark.xfail(reason="fastparquet does not support int96RebaseModeInWrite, for dates before "
                                       "1582-10-15 or timestamps before 1900-01-01T00:00:00Z. "
                                       "This messes up reads from Apache Spark and the plugin.")),
    pytest.param(
        ArrayGen(nullable=False, child_gen=IntegerGen(nullable=False)), 'int96',
        marks=pytest.mark.xfail(reason="fastparquet fails to serialize array elements with any available encoding. "
                                       "E.g. \"Error converting column 'a' to bytes using encoding JSON. "
                                       "Original error: Object of type int32 is not JSON serializable\".")),
    (StructGen(nullable=False, children=[('first', IntegerGen(nullable=False))]), 'int96'),
    pytest.param(
        StructGen(nullable=True, children=[('first', IntegerGen(nullable=False))]), 'int96',
        marks=pytest.mark.xfail(reason="fastparquet fails to read nullable Struct columns written from Apache Spark. "
                                       "It fails the rewrite to parquet, thereby failing the test.")),
], ids=idfn)
def test_reading_file_rewritten_with_fastparquet(column_gen, time_format, spark_tmp_path):
    """
    This test is a workaround to test data-types that have problems being converted
    from Spark dataframes to Pandas dataframes.
    For instance, sparkDF.toPandas() incorrectly converts ARRAY<INT> columns into
    STRING columns.
    This test writes the Spark dataframe into a temporary file, and then uses
    `fastparquet` to read and write the file again, to the final destination.
    The final file should be in the correct format, with the right datatypes.
    This is then checked for read-accuracy, via CPU and GPU.
    """
    suffix = "/FASTPARQUET_WRITE_PATH"
    hdfs_data_path = spark_tmp_path + suffix
    local_base_path = (spark_tmp_path + "_local")
    local_data_path = local_base_path + suffix

    def rewrite_with_fastparquet(spark, data_gen):
        """
        This helper function (eventually) writes data generated from `data_gen` to the local filesystem,
        via fastparquet.
        To preserve data types from data_gen, the writes are done first through Spark, thus:
          1. Write to HDFS with Spark. (This preserves data types.)
          2. Copy the data to local FS (so that fastparquet can read it).
          3. Read data with fastparquet, write it back out to local FS with fastparquet.
          4. Copy the fastparquet output back to HDFS, for reads with Spark.
        """
        import fastparquet
        hdfs_tmp_data_path = hdfs_data_path + "_tmp"
        spark_df = gen_df(spark, data_gen, legacy_fastparquet_valid_row_count)
        # 1. Write to HDFS with Spark.
        spark_df.repartition(1).write.mode("overwrite").parquet(hdfs_tmp_data_path)
        # Make local base directory.
        os.makedirs(name=local_base_path, exist_ok=True)
        # 2. Copy Spark-written data to local filesystem, for read with Parquet.
        local_tmp_data_path = local_data_path + "_tmp"
        copy_to_local(spark=spark, hdfs_source=hdfs_tmp_data_path, local_target=local_tmp_data_path)
        # 3. Read local tmp data with fastparquet, rewrite to final local path, with fastparquet.
        pandas_df = fastparquet.ParquetFile(local_tmp_data_path).to_pandas()
        fastparquet.write(local_data_path, pandas_df, times=time_format)
        # 4. Copy fastparquet-written data back to HDFS, so that Spark can read it.
        copy_from_local(spark=spark, local_source=local_data_path, hdfs_target=hdfs_data_path)
        # Local data can now be cleaned up.
        delete_local_directory(local_base_path)

    gen = StructGen([('a', column_gen),
                     ('part', IntegerGen(nullable=False))], nullable=False)
    # Write data with CPU session.
    with_cpu_session(
        lambda spark: rewrite_with_fastparquet(spark, gen)
    )
    # Read Parquet with CPU (Apache Spark) and GPU (plugin), and compare records.
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(hdfs_data_path),
        rebase_write_corrected_conf)
