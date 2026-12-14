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
{"spark":["350"],"carryForward":"sameMinor"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg.parquet

import java.io.{ByteArrayOutputStream, IOException}
import java.nio.{ByteBuffer, ByteOrder}
import java.util.{List => JList, OptionalLong}

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.io.{InputFile, SeekableInputStream}
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.ByteBufferAllocator
import org.apache.iceberg.shaded.org.apache.parquet.column.{Encoding, EncodingStats}
import org.apache.iceberg.shaded.org.apache.parquet.column.statistics.Statistics
import org.apache.iceberg.shaded.org.apache.parquet.format.{DictionaryPageHeader, Encoding => FormatEncoding, PageHeader, PageType, Util}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, CompressionCodecName}
import org.apache.iceberg.shaded.org.apache.parquet.schema.{MessageType, PrimitiveType}
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.iceberg.shaded.org.apache.parquet.schema.Type.Repetition
import org.apache.iceberg.types.Types
import org.scalatest.funsuite.AnyFunSuite

class GpuDictionaryRowGroupFilterSuite extends AnyFunSuite {

  private class StubIcebergFile(size: Long) extends InputFile {
    override def getLength: Long = size
    override def newStream(): SeekableInputStream =
      throw new UnsupportedOperationException("Expected readVectored")
    override def location(): String = "memory:///dict-filter-test.parquet"
    override def exists(): Boolean = true
  }

  private class InMemoryInputFile(bytes: Array[Byte], failOffset: Long = -1L)
    extends IcebergInputFile(new StubIcebergFile(bytes.length), OptionalLong.of(bytes.length)) {
    override def readVectored(output: HostMemoryBuffer, copyRanges: JList[CopyRange]): Unit = {
      copyRanges.asScala.foreach { range =>
        if (failOffset >= 0L && range.getInputOffset == failOffset) {
          throw new IOException("injected dictionary read failure")
        }
        output.setBytes(range.getOutputOffset, bytes, Math.toIntExact(range.getInputOffset),
          Math.toIntExact(range.getLength))
      }
    }
  }

  private class ReleaseTrackingAllocator(failRelease: Boolean) extends ByteBufferAllocator {
    var allocated = 0
    var released = 0

    override def allocate(size: Int): ByteBuffer = {
      allocated += 1
      ByteBuffer.allocate(size)
    }

    override def release(buffer: ByteBuffer): Unit = {
      released += 1
      if (failRelease) {
        throw new IllegalStateException("injected close release failure")
      }
    }

    override def isDirect: Boolean = false
  }

  private def dictionaryPageBytes(values: Seq[Int]): Array[Byte] = {
    val raw = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    values.foreach(raw.putInt)
    val body = raw.array()
    val header = new PageHeader(PageType.DICTIONARY_PAGE, body.length, body.length)
    header.setDictionary_page_header(
      new DictionaryPageHeader(values.size, FormatEncoding.PLAIN_DICTIONARY))
    val out = new ByteArrayOutputStream()
    Util.writePageHeader(header, out)
    out.write(body)
    out.toByteArray
  }

  private def intPrimitive(name: String, id: Int): PrimitiveType =
    new PrimitiveType(Repetition.OPTIONAL, PrimitiveTypeName.INT32, name).withId(id)

  private def dictColumn(
      primitive: PrimitiveType,
      offset: Long,
      pageLen: Int): ColumnChunkMetaData = {
    val encodingStats = new EncodingStats.Builder()
      .addDictEncoding(Encoding.PLAIN)
      .addDataEncoding(Encoding.RLE_DICTIONARY)
      .build()
    val stats: Statistics[_] = Statistics.getBuilderForReading(primitive)
      .withNumNulls(0L)
      .build()
    ColumnChunkMetaData.get(
      ColumnPath.get(primitive.getName),
      primitive,
      CompressionCodecName.UNCOMPRESSED,
      encodingStats,
      Set(Encoding.RLE_DICTIONARY, Encoding.RLE).asJava,
      stats,
      offset + pageLen,
      offset,
      3L,
      pageLen.toLong,
      pageLen.toLong)
  }

  private def buildFilter(
      failClose: Boolean): (GpuParquetFileReader, GpuDictionaryRowGroupFilter, BlockMetaData,
      ReleaseTrackingAllocator) = {
    val c0Type = intPrimitive("c0", 1)
    val c1Type = intPrimitive("c1", 2)
    val fileSchema = new MessageType("table", c0Type, c1Type)
    val requiredSchema = new Schema(
      Types.NestedField.optional(1, "c0", Types.IntegerType.get()),
      Types.NestedField.optional(2, "c1", Types.IntegerType.get()))

    val prefix = 16
    val c0Page = dictionaryPageBytes(Seq(1, 2, 3))
    val c1Page = dictionaryPageBytes(Seq(10, 20, 30))
    val fileBytes = new Array[Byte](prefix) ++ c0Page ++ c1Page
    val c0Offset = prefix.toLong
    val c1Offset = c0Offset + c0Page.length

    val block = new BlockMetaData()
    block.setRowCount(3L)
    block.addColumn(dictColumn(c0Type, c0Offset, c0Page.length))
    block.addColumn(dictColumn(c1Type, c1Offset, c1Page.length))

    val allocator = new ReleaseTrackingAllocator(failClose)
    val options = ParquetReadOptions.builder().withAllocator(allocator).build()
    val reader = new GpuParquetFileReader(
      new InMemoryInputFile(fileBytes, failOffset = c1Offset), options, Map.empty)
    val predicate = Expressions.and(Expressions.equal("c0", 2), Expressions.equal("c1", 20))
    val rgFilter = new GpuDictionaryRowGroupFilter(
      reader, fileSchema, requiredSchema, predicate, true, Map.empty, (_, _) => (),
      4096, 8 << 20, 16 << 20)
    (reader, rgFilter, block, allocator)
  }

  test("keeps row group when dictionary load fails and store close succeeds") {
    val (reader, rgFilter, block, allocator) = buildFilter(failClose = false)
    withResource(reader) { _ =>
      withResource(rgFilter) { f =>
        assert(f.shouldRead(block))
      }
    }
    assert(allocator.allocated == 1 && allocator.released == 1)
  }

  test("propagates store close failure when dictionary load also throws ParquetDecodingException") {
    val (reader, rgFilter, block, allocator) = buildFilter(failClose = true)
    withResource(reader) { _ =>
      withResource(rgFilter) { f =>
        val failure = intercept[IllegalStateException](f.shouldRead(block))
        assert(failure.getMessage == "injected close release failure")
      }
    }
    assert(allocator.allocated == 1 && allocator.released == 1)
  }
}
