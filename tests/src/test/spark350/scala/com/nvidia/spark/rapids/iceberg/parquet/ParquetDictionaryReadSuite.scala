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
import com.nvidia.spark.rapids.GpuMetric.ICEBERG_DICT_FILTER_TIME
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.hadoop.fs.FileUtil
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.BytesInput
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.types.Types
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.getBuilder

class ParquetDictionaryReadSuite extends AnyFunSuite with Matchers {
  private def readBytes(input: BytesInput): Array[Byte] = {
    val out = new ByteArrayOutputStream(Math.toIntExact(input.size()))
    input.writeAllTo(out)
    out.toByteArray
  }

  test("GPU and CPU dictionary readers read the same dictionary pages and filter row groups") {
    val warehouse = Files.createTempDirectory("iceberg-dictionary-reads")
    TrampolineUtil.cleanupAnyExistingSession()
    try {
      val spark = getBuilder().master("local[1]").appName("Iceberg dictionary reads")
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        .config("spark.sql.extensions",
          "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.adaptive.enabled", "false")
        .getOrCreate()
      spark.conf.set("spark.sql.catalog.dict_test", "org.apache.iceberg.spark.SparkCatalog")
      spark.conf.set("spark.sql.catalog.dict_test.type", "hadoop")
      spark.conf.set("spark.sql.catalog.dict_test.warehouse", warehouse.toUri.toString)
      spark.conf.set("spark.rapids.sql.enabled", "false")
      spark.sql("CREATE TABLE dict_test.default.data USING ICEBERG " +
        "TBLPROPERTIES ('format-version'='2') AS " +
        "SELECT CAST(id % 4 AS INT) AS id, CAST(id % 4 AS STRING) AS payload " +
        "FROM range(0, 2000, 1, 2)")

      val files = withResource(Files.walk(warehouse)) { paths =>
        paths.iterator().asScala.filter(_.toString.endsWith(".parquet")).toVector
      }
      files should not be empty

      val schema = new Schema(
        Types.NestedField.required(1, "id", Types.IntegerType.get()),
        Types.NestedField.required(2, "payload", Types.StringType.get()))
      val options = ParquetReadOptions.builder().build()

      files.foreach { file =>
        val localInput = org.apache.iceberg.Files.localInput(file.toFile)
        val gpuInput = new IcebergInputFile(localInput)
        val dictFilterTime = new LocalGpuMetric
        val metrics: Map[String, GpuMetric] = Map(ICEBERG_DICT_FILTER_TIME -> dictFilterTime)

        withResource(ParquetFileReader.open(GpuParquetIO.file(localInput), options)) { reader =>
          withResource(new GpuParquetFileReader(gpuInput, options, Map.empty)) { gpuReader =>
            val blocks = reader.getRowGroups.asScala
            blocks should not be empty
            val fileSchema = reader.getFileMetaData.getSchema
            val factory = gpuReader.getDictionaryReaders
            blocks.foreach { block =>
              val cpuStore: DictionaryPageReadStore = reader.getDictionaryReader(block)
              try {
                withResource(factory.apply(block)) { gpuStore =>
                  fileSchema.getColumns.asScala.foreach { column =>
                    val gpuPage = gpuStore.readDictionaryPage(column)
                    val cpuPage = cpuStore.readDictionaryPage(column)
                    gpuPage should not be null
                    cpuPage should not be null
                    readBytes(gpuPage.getBytes) shouldBe readBytes(cpuPage.getBytes)
                    gpuPage.getDictionarySize shouldBe cpuPage.getDictionarySize
                    gpuPage.getEncoding shouldBe cpuPage.getEncoding
                  }
                }
              } finally {
                cpuStore match {
                  case closeable: AutoCloseable => closeable.close()
                  case _ =>
                }
              }
            }

            for (value <- Seq("2", "1.5")) {
              val expr = Expressions.equal("payload", value)
              val gpuFilter = ShimUtils.rowGroupFilter(
                gpuReader, schema, fileSchema, expr, true, metrics)
              val cpuFilter = ParquetReadUtils.rowGroupFilter(
                reader.getRowGroups, schema, fileSchema, expr, true,
                NoopMetric, NoopMetric, NoopMetric, (block, dictionary) => {
                  val cpuStore: DictionaryPageReadStore = reader.getDictionaryReader(block)
                  try {
                    dictionary.shouldRead(fileSchema, block, cpuStore)
                  } finally {
                    cpuStore match {
                      case closeable: AutoCloseable => closeable.close()
                      case _ =>
                    }
                  }
                }, block => reader.getBloomFilterDataReader(block))
              blocks.indices.foreach { idx =>
                gpuFilter.test(idx) shouldBe cpuFilter.test(idx)
              }
            }
          }
        }
        dictFilterTime.value should be > 0L
      }
    } finally {
      TrampolineUtil.cleanupAnyExistingSession()
      FileUtil.fullyDelete(warehouse.toFile)
    }
  }
}
