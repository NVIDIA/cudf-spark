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

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.GpuBatchScanExec
import org.apache.hadoop.fs.FileUtil
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.getBuilder

class ParquetBloomIntegrationSuite extends AnyFunSuite with Matchers {
  test("Iceberg bloom predicates preserve CPU and GPU results for both reader modes") {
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
        "'write.parquet.bloom-filter-enabled.column.id'='true') AS " +
        "SELECT id * 2 AS id FROM range(0, 2000, 1, 2)")
      withResource(Files.walk(warehouse)) { paths =>
        val files = paths.iterator().asScala.filter(_.toString.endsWith(".parquet")).toSeq
        files should not be empty
        files.foreach { file =>
          withResource(ParquetFileReader.open(GpuParquetIO.file(
              org.apache.iceberg.Files.localInput(file.toFile)))) { reader =>
            reader.getRowGroups.asScala.foreach { block =>
              val column = block.getColumns.get(0)
              column.getBloomFilterOffset should be >= 0L
              column.getEncodingStats.hasNonDictionaryEncodedPages shouldBe true
            }
          }
        }
      }
      for (value <- Seq(500, 501)) {
        val query = s"SELECT id FROM bloom_test.default.data WHERE id = $value"
        spark.conf.set("spark.rapids.sql.enabled", "false")
        val expected = spark.sql(query).collect().toSeq
        spark.conf.set("spark.rapids.sql.enabled", "true")
        for (reader <- Seq("COALESCING", "MULTITHREADED")) {
          spark.conf.set("spark.rapids.sql.format.parquet.reader.type", reader)
          val df = spark.sql(query)
          df.collect().toSeq shouldBe expected
          df.queryExecution.executedPlan.find(_.isInstanceOf[GpuBatchScanExec])
            .isDefined shouldBe true
        }
      }
    } finally {
      TrampolineUtil.cleanupAnyExistingSession()
      FileUtil.fullyDelete(warehouse.toFile)
    }
  }
}
