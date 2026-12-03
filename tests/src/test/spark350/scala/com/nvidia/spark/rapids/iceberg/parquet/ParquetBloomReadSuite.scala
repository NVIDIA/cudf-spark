/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*** spark-rapids-shim-json-lines
{"spark":["350","400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg.parquet

import java.io.ByteArrayOutputStream
import java.nio.file.Files

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric, NoopMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric.{ICEBERG_BLOOM_FILTER_TIME, ICEBERG_BLOOM_LOAD_COUNT,
  ICEBERG_BLOOM_LOAD_TIME, ICEBERG_ROW_GROUPS_PRUNED_BY_BLOOM}
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.hadoop.fs.FileUtil
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.types.Types
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.getBuilder

class ParquetBloomReadSuite extends AnyFunSuite with Matchers {
  test("GPU and CPU bloom filter readers read the same bloom filter data and record metrics") {
    val warehouse = Files.createTempDirectory("iceberg-bloom-reads")
    TrampolineUtil.cleanupAnyExistingSession()
    try {
      val spark = getBuilder().master("local[1]").appName("Iceberg bloom reads")
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .config("spark.sql.extensions",
          "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
      spark.conf.set("spark.sql.catalog.bloom_test", "org.apache.iceberg.spark.SparkCatalog")
      spark.conf.set("spark.sql.catalog.bloom_test.type", "hadoop")
      spark.conf.set("spark.sql.catalog.bloom_test.warehouse", warehouse.toUri.toString)
      spark.conf.set("spark.rapids.sql.enabled", "false")
      spark.sql("CREATE TABLE bloom_test.default.data USING ICEBERG " +
        "TBLPROPERTIES ('format-version'='2', 'write.parquet.dict-size-bytes'='1', " +
        "'write.parquet.bloom-filter-enabled.column.id'='true', " +
        "'write.parquet.bloom-filter-enabled.column.other'='true') AS " +
        "SELECT CAST(id * 2 AS INT) AS id, CAST(id * 2 + 20 AS INT) AS other " +
        "FROM range(0, 2000, 1, 1)")

      val files = withResource(Files.walk(warehouse)) { paths =>
        paths.iterator().asScala.filter(_.toString.endsWith(".parquet")).toVector
      }
      files should not be empty

      val schema = new Schema(
        Types.NestedField.required(1, "id", Types.IntegerType.get()),
        Types.NestedField.required(2, "other", Types.IntegerType.get()))
      val options = ParquetReadOptions.builder().build()

      files.foreach { file =>
        val localInput = org.apache.iceberg.Files.localInput(file.toFile)
        val gpuInput = new IcebergInputFile(localInput)
        val loadTime = new LocalGpuMetric
        val loadCount = new LocalGpuMetric
        val filterTime = new LocalGpuMetric
        val prunedCount = new LocalGpuMetric
        val metrics: Map[String, GpuMetric] = Map(
          ICEBERG_BLOOM_LOAD_TIME -> loadTime,
          ICEBERG_BLOOM_LOAD_COUNT -> loadCount,
          ICEBERG_BLOOM_FILTER_TIME -> filterTime,
          ICEBERG_ROW_GROUPS_PRUNED_BY_BLOOM -> prunedCount)

        withResource(ParquetFileReader.open(GpuParquetIO.file(localInput), options)) { reader =>
          withResource(new GpuParquetFileReader(gpuInput, options, Map.empty)) { gpuReader =>
            val blocks = reader.getRowGroups.asScala
            blocks should not be empty
            val factory = gpuReader.getBloomFilterReaders(loadTime, loadCount)
            blocks.foreach { block =>
              val actual = factory.apply(block)
              val expected = reader.getBloomFilterDataReader(block)
              block.getColumns.asScala.foreach { column =>
                val gpuBloom = actual.readBloomFilter(column)
                val cpuBloom = expected.readBloomFilter(column)
                gpuBloom should not be null
                cpuBloom should not be null
                val gpuBytes = new ByteArrayOutputStream
                val cpuBytes = new ByteArrayOutputStream
                gpuBloom.writeTo(gpuBytes)
                cpuBloom.writeTo(cpuBytes)
                gpuBytes.toByteArray shouldBe cpuBytes.toByteArray
              }
            }

            val fileSchema = reader.getFileMetaData.getSchema
            for (value <- Seq(500, 501)) {
              val expr = Expressions.equal("id", Int.box(value))
              val gpuFilter = ShimUtils.rowGroupFilter(
                gpuReader, schema, fileSchema, expr, true, metrics)
              val cpuFilter = ParquetReadUtils.rowGroupFilter(
                reader.getRowGroups, schema, fileSchema, expr, true,
                NoopMetric, NoopMetric, NoopMetric, (block, dictionary) =>
                  dictionary.shouldRead(fileSchema, block, reader.getDictionaryReader(block)),
                block => reader.getBloomFilterDataReader(block))
              blocks.indices.foreach { idx =>
                gpuFilter.test(idx) shouldBe cpuFilter.test(idx)
              }
            }
          }
        }
        loadCount.value should be > 0L
        loadTime.value should be > 0L
        filterTime.value should be > 0L
        prunedCount.value should be > 0L
      }
    } finally {
      TrampolineUtil.cleanupAnyExistingSession()
      FileUtil.fullyDelete(warehouse.toFile)
    }
  }
}
