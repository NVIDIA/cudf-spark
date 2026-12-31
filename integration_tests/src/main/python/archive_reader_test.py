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

import io
import os
import tarfile
from contextlib import closing

import pytest

from asserts import assert_gpu_and_cpu_are_equal_collect, assert_gpu_fallback_collect
from marks import allow_non_gpu, ignore_order
from spark_session import is_spark_430_or_later, with_cpu_session


@pytest.mark.skipif(not is_spark_430_or_later(), reason="Archive file readers require Spark 4.3+")
@pytest.mark.parametrize('file_format', [
    'csv', 'json', 'parquet', 'orc',
    pytest.param('avro', marks=pytest.mark.skipif(
        os.environ.get('INCLUDE_SPARK_AVRO_JAR', 'false') == 'false',
        reason="INCLUDE_SPARK_AVRO_JAR is disabled"))])
@pytest.mark.parametrize('ignore_corrupt', ['false', 'true'])
@allow_non_gpu('FileSourceScanExec', 'ColumnarToRowExec')
@ignore_order(local=True)
def test_archive_reader_fallback(spark_tmp_path, file_format, ignore_corrupt):
    source_path = spark_tmp_path + '/source'
    archive_path = spark_tmp_path + '/data.tar'
    schema = 'id long, payload string'

    def setup(spark):
        spark.range(3).selectExpr('id', "concat('row_', id) AS payload") \
            .coalesce(1).write.format(file_format).save(source_path)
        jvm = spark._jvm
        path = jvm.org.apache.hadoop.fs.Path(source_path)
        fs = path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
        with io.BytesIO() as buffer:
            with tarfile.open(fileobj=buffer, mode='w') as archive:
                for status in fs.listStatus(path):
                    name = status.getPath().getName()
                    if status.isFile() and name.startswith('part-'):
                        with closing(fs.open(status.getPath())) as stream:
                            data = bytes(stream.readAllBytes())
                        entry = tarfile.TarInfo(name)
                        entry.size = len(data)
                        archive.addfile(entry, io.BytesIO(data))
            with closing(fs.create(jvm.org.apache.hadoop.fs.Path(archive_path), True)) as output:
                output.write(bytearray(buffer.getvalue()))

    with_cpu_session(setup)
    conf = {
        'spark.sql.sources.useV1SourceList': file_format,
        'spark.sql.files.archive.reader.enabled': 'true',
        'spark.sql.files.ignoreCorruptFiles': ignore_corrupt,
        f'spark.cudf.sql.format.{file_format}.enabled': 'true',
        f'spark.cudf.sql.format.{file_format}.read.enabled': 'true'}

    def read(spark):
        return spark.read.schema(schema).format(file_format).load(archive_path)

    # Require real rows independently of parity: ignoreCorruptFiles must not hide archive loss.
    rows = with_cpu_session(lambda spark: read(spark).collect(), conf=conf)
    assert sorted(tuple(row) for row in rows) == [(i, f'row_{i}') for i in range(3)]
    assert_gpu_fallback_collect(read, cpu_fallback_class_name='FileSourceScanExec', conf=conf)


@pytest.mark.skipif(not is_spark_430_or_later(), reason="Archive file readers require Spark 4.3+")
@ignore_order(local=True)
def test_archive_reader_config_whitespace_false(spark_tmp_path):
    source_path = spark_tmp_path + '/parquet_source'
    with_cpu_session(lambda spark: spark.range(3).write.parquet(source_path))
    conf = {
        'spark.sql.sources.useV1SourceList': 'parquet',
        'spark.sql.files.archive.reader.enabled': ' false '}
    assert_gpu_and_cpu_are_equal_collect(
        lambda spark: spark.read.parquet(source_path),
        conf=conf)
