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

import java.nio.file.Files

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import org.apache.hadoop.fs.FileUtil
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.scalatest.concurrent.Eventually
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.getBuilder

class ParquetFooterReadSuite extends AnyFunSuite with Matchers with Eventually {
  test("GPU and CPU footer readers read the same Parquet metadata and populate FileCache") {
    val warehouse = Files.createTempDirectory("iceberg-footer-reads")
    TrampolineUtil.cleanupAnyExistingSession()
    try {
      val spark = getBuilder().master("local[1]").appName("Iceberg footer reads")
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .config("spark.sql.extensions",
          "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.rapids.filecache.enabled", "true")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
      spark.conf.set("spark.sql.catalog.footer_test", "org.apache.iceberg.spark.SparkCatalog")
      spark.conf.set("spark.sql.catalog.footer_test.type", "hadoop")
      spark.conf.set("spark.sql.catalog.footer_test.warehouse", warehouse.toUri.toString)
      spark.conf.set("spark.rapids.sql.enabled", "false")
      spark.sql("CREATE TABLE footer_test.default.data USING ICEBERG " +
        "TBLPROPERTIES ('format-version'='2', 'write.parquet.row-group-size-bytes'='1024', " +
        "'write.parquet.page-size-bytes'='512', 'write.parquet.page-row-limit'='100') AS " +
        "SELECT id, CAST(id % 4 AS STRING) AS payload FROM range(0, 2000, 1, 1)")

      val files = withResource(Files.walk(warehouse)) { paths =>
        paths.iterator().asScala.filter(_.toString.endsWith(".parquet")).toVector
      }
      files should not be empty

      files.foreach { file =>
        val localInput = org.apache.iceberg.Files.localInput(file.toFile)
        val gpuInput = new IcebergInputFile(localInput)
        val hits = new LocalGpuMetric
        val misses = new LocalGpuMetric
        val metrics: Map[String, GpuMetric] = Map(
          GpuMetric.FILECACHE_FOOTER_HITS -> hits,
          GpuMetric.FILECACHE_FOOTER_MISSES -> misses)
        val fullOptions = ParquetReadOptions.builder().build()

        withResource(ParquetFileReader.open(GpuParquetIO.file(localInput), fullOptions)) {
          cpuReader =>
            withResource(new GpuParquetFileReader(gpuInput, fullOptions, metrics)) { gpuReader =>
              gpuReader.getFileMetaData.getSchema shouldBe cpuReader.getFileMetaData.getSchema
              gpuReader.getFileMetaData.getKeyValueMetaData shouldBe
                cpuReader.getFileMetaData.getKeyValueMetaData
              gpuReader.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount)) shouldBe
                cpuReader.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount))
            }
        }
        eventually(timeout(Span(30, Seconds))) {
          withResource(FileCache.get.getFooter(gpuInput)) { _.isDefined shouldBe true }
        }

        val halfLen = localInput.getLength / 2
        val rangedOptions = ParquetReadOptions.builder().withRange(0, halfLen).build()
        withResource(ParquetFileReader.open(GpuParquetIO.file(localInput), rangedOptions)) {
          cpuRanged =>
            val gpuRangedOptions = ParquetReadOptions.builder()
              .withMetadataFilter(rangedOptions.getMetadataFilter).build()
            withResource(new GpuParquetFileReader(gpuInput, gpuRangedOptions, metrics)) {
              gpuRanged =>
                gpuRanged.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount)) shouldBe
                  cpuRanged.getRowGroups.asScala.map(b => (b.getStartingPos, b.getRowCount))
            }
        }
        misses.value shouldBe 1L
        hits.value shouldBe 1L
      }
    } finally {
      TrampolineUtil.cleanupAnyExistingSession()
      FileUtil.fullyDelete(warehouse.toFile)
    }
  }
}
