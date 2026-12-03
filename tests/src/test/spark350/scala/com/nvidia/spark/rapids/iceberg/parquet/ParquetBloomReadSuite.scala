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

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.NoopMetric
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader

class ParquetBloomReadSuite extends ParquetMetadataReadSuiteBase {
  test("direct bloom reads match native bytes and cache decoded objects") {
    val data = pruningBytes(dictionary = false)
    val input = new MemoryFile(data)
    input.failOpen = true
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate))) {
      reader =>
        val block = reader.getRowGroups.get(0)
        val actual = GpuParquetBloomFilterReader.factory(input).apply(block)
        val expected = reader.getBloomFilterDataReader(block)
        block.getColumns.asScala.foreach { column =>
          val bloom = actual.readBloomFilter(column)
          bloom should not be null
          val bytes = new ByteArrayOutputStream
          val nativeBytes = new ByteArrayOutputStream
          bloom.writeTo(bytes)
          expected.readBloomFilter(column).writeTo(nativeBytes)
          bytes.toByteArray shouldBe nativeBytes.toByteArray
          val reads = input.vectorReads.size
          (actual.readBloomFilter(column) eq bloom) shouldBe true
          input.vectorReads.size shouldBe reads
        }
    }
    input.opens shouldBe 0
  }

  test("Iceberg bloom pruning matches native results, short-circuits AND, and is case-aware") {
    val data = pruningBytes(dictionary = false, bloomNDV = 100000)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      val schema = reader.getFileMetaData.getSchema
      val filter = Expressions.and(Expressions.equal("ID", Int.box(3)),
        Expressions.equal("OTHER", Int.box(23)))
      val expected = ShimUtils.rowGroupFilter(reader, filterSchema, schema, filter, false,
        NoopMetric)
      val actual = ShimUtils.rowGroupFilter(reader, input, options, filterSchema, schema,
        filter, false, NoopMetric)
      actual.test(0) shouldBe expected.test(0)
      actual.test(0) shouldBe false
      // The first rejected column short-circuits AND without reading the second column's bloom.
      val otherOffset = reader.getRowGroups.get(0).getColumns.get(1).getBloomFilterOffset
      input.vectorReads should not be empty
      all(input.vectorReads.flatten.map(_.getInputOffset)) should be < otherOffset
    }
    input.opens shouldBe 0
  }

  test("statistics and dictionary rejection skip all bloom I/O") {
    val data = pruningBytes(dictionary = true)
    val input = new MemoryFile(data)
    input.failOpen = true
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate),
        options)) { reader =>
      for (value <- Seq(-1, 3)) {
        val predicate = ShimUtils.rowGroupFilter(reader, input, options, filterSchema,
          reader.getFileMetaData.getSchema, Expressions.equal("id", Int.box(value)), true,
          NoopMetric)
        predicate.test(0) shouldBe false
        if (value == -1) input.vectorReads shouldBe empty
      }
      val bloomStart = reader.getRowGroups.get(0).getColumns.asScala
        .map(_.getBloomFilterOffset).filter(_ >= 0).min
      all(input.vectorReads.flatten.map(_.getInputOffset)) should be < bloomStart
    }
    input.opens shouldBe 0
  }

  test("missing bloom lengths and truncated records preserve native behavior") {
    val data = rewriteFooter(pruningBytes(dictionary = false, bloomNDV = 100000)) { footer =>
      footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach(
        column => column.getMeta_data.getClass.getMethods
          .find(_.getName == "unsetBloom_filter_length")
          .foreach(_.invoke(column.getMeta_data))))
    }
    val input = new MemoryFile(data)
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate))) {
      reader =>
        val block = reader.getRowGroups.get(0)
        val bloom = GpuParquetBloomFilterReader.factory(input)
          .apply(block).readBloomFilter(block.getColumns.get(0))
        bloom should not be null
        bloom.findHash(bloom.hash(2)) shouldBe true
        input.vectorReads.size should be >= 2
    }
    val truncated = rewriteFooter(data) { footer =>
      footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach(
        _.getMeta_data.setBloom_filter_offset(data.length - 1L)))
    }
    val broken = new MemoryFile(truncated)
    val options = ParquetReadOptions.builder().build()
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(truncated).getDelegate),
        options)) { reader =>
      val block = reader.getRowGroups.get(0)
      GpuParquetBloomFilterReader.factory(broken).apply(block)
        .readBloomFilter(block.getColumns.get(0)) shouldBe null
      val filter = Expressions.equal("id", Int.box(3))
      val actual = ShimUtils.rowGroupFilter(reader, broken, options, filterSchema,
        reader.getFileMetaData.getSchema, filter, true, NoopMetric)
      val expected = ShimUtils.rowGroupFilter(reader, filterSchema,
        reader.getFileMetaData.getSchema, filter, true, NoopMetric)
      intercept[IllegalStateException] { actual.test(0) }
      intercept[IllegalStateException] { expected.test(0) }
    }
  }

  test("corrupt bloom header without length fails in a single bounded read") {
    val data = rewriteFooter(pruningBytes(dictionary = false, bloomNDV = 100000)) { footer =>
      footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach { column =>
        column.getMeta_data.getClass.getMethods
          .find(_.getName == "unsetBloom_filter_length")
          .foreach(_.invoke(column.getMeta_data))
        // Offset 0 points at PAR1 magic bytes instead of a Thrift BloomFilterHeader.
        column.getMeta_data.setBloom_filter_offset(0L)
      })
    }
    val input = new MemoryFile(data)
    input.failOpen = true
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate))) {
      reader =>
        val block = reader.getRowGroups.get(0)
        GpuParquetBloomFilterReader.factory(input).apply(block)
          .readBloomFilter(block.getColumns.get(0)) shouldBe null
        input.vectorReads.size shouldBe 1
        all(input.vectorReads.flatten.map(_.getLength)) should be <= 32L * 1024
    }
    input.opens shouldBe 0
  }

  test("bloom read ahead is reused across row groups and failed reads can be retried") {
    val data = pruningBytes(dictionary = false, rows = 5000,
      distinct = 1000, bloomNDV = 1000, rowGroupBytes = 4096)
    val input = new MemoryFile(data)
    input.failOpen = true
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate))) {
      reader =>
        val blocks = reader.getRowGroups.asScala
        blocks.size should be > 1
        val factory = GpuParquetBloomFilterReader.factory(input)
        val first = factory.apply(blocks.head)
        input.failVectorRead = true
        first.readBloomFilter(blocks.head.getColumns.get(0)) shouldBe null
        input.failVectorRead = false
        val failures = input.vectorReads.size
        first.readBloomFilter(blocks.head.getColumns.get(0)) should not be null
        blocks.foreach { block =>
          val bloom = factory.apply(block).readBloomFilter(block.getColumns.get(0))
          bloom should not be null
          val present = block.getColumns.get(0).getStatistics.genericGetMin
            .asInstanceOf[Integer].intValue()
          bloom.findHash(bloom.hash(present)) shouldBe true
        }
        input.vectorReads.size - failures should be < blocks.size
        all(input.vectorReads.flatten.map(_.getLength)) should be <= 32L * 1024
    }
    input.opens shouldBe 0
  }
}
