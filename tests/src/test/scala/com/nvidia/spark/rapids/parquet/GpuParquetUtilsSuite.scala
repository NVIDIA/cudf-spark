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

package com.nvidia.spark.rapids.parquet

import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets
import java.util.Collections

import scala.collection.JavaConverters._

import ai.rapids.cudf.DType
import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, HostMemoryOutputStream}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.fileio.{RapidsFileIO, RapidsInputFile, RapidsOutputFile, SeekableInputStream}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.bytes.BytesUtils
import org.apache.parquet.column.Encoding
import org.apache.parquet.column.statistics.Statistics
import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, CompressionCodecName, FileMetaData}
import org.apache.parquet.schema.{MessageTypeParser, PrimitiveType}
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.parquet.schema.Type.Repetition
import org.mockito.Mockito.{mock, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.execution.QueryExecutionException
import org.apache.spark.sql.types.{IntegerType, MetadataBuilder, StructField, StructType}

class GpuParquetUtilsSuite extends AnyFunSuite {
  private val largeRowIndex = Int.MaxValue.toLong + 1
  for ((name, ranges, expected) <- Seq(
      ("empty", Array.empty[(Long, Int)], Seq.empty[Long]),
      ("single", Array(5L -> 3), Seq(5L, 6L, 7L)),
      ("zero-length", Array(5L -> 0), Seq.empty[Long]),
      ("disjoint", Array(5L -> 2, largeRowIndex -> 2),
        Seq(5L, 6L, largeRowIndex, largeRowIndex + 1)),
      ("disjoint and zero-length", Array(5L -> 2, 10L -> 0, largeRowIndex -> 2),
        Seq(5L, 6L, largeRowIndex, largeRowIndex + 1)))) {
    test(s"build row indexes from $name ranges") {
      withResource(GpuParquetUtils.buildRowIndexColumn(ranges)) { indexes =>
        assert(indexes.getType == DType.INT64)
        withResource(indexes.copyToHost()) { host =>
          assert((0 until host.getRowCount.toInt).map(index => host.getLong(index)) == expected)
        }
      }
    }
  }

  private object ScanMetadata extends ParquetPartitionReaderBase {
    override def fileIO: RapidsFileIO = throw new UnsupportedOperationException
    override def conf: Configuration = new Configuration(false)
    override def execMetrics: Map[String, GpuMetric] = Map.empty
    override def isSchemaCaseSensitive: Boolean = true
    override def compressCfg: CpuCompressionConfig = CpuCompressionConfig.disabled()

    def relocate(blocks: Seq[BlockMetaData], start: Long): Seq[BlockMetaData] =
      computeBlockMetaData(blocks, start)
  }

  private def column(name: String, data: Long, dictionary: Long,
      bytes: Long, uncompressedBytes: Long = -1L): ColumnChunkMetaData = {
    val primitive = new PrimitiveType(Repetition.REQUIRED, PrimitiveTypeName.INT64, name)
    val encoding = if (dictionary > 0) Encoding.RLE_DICTIONARY else Encoding.PLAIN
    val uncompressed = if (uncompressedBytes == -1L) bytes * 2 else uncompressedBytes
    ColumnChunkMetaData.get(ColumnPath.get(name), primitive, CompressionCodecName.UNCOMPRESSED,
      null, Collections.singleton(encoding), Statistics.createStats(primitive),
      data, dictionary, 7L, bytes, uncompressed)
  }

  private def block(columns: ColumnChunkMetaData*): BlockMetaData = {
    val result = new BlockMetaData
    result.setRowCount(7L)
    columns.foreach(result.addColumn)
    result.setTotalByteSize(columns.map(_.getTotalUncompressedSize).sum)
    result
  }

  test("scan relocation preserves column chunk starts across blocks and footer round trips") {
    val dictionary = column("dictionary", 120L, 100L, 80L)
    val plain = column("plain", 500L, 0L, 40L)
    val other = column("other", 950L, 900L, 100L)
    val originals = Seq(block(dictionary, plain), block(other))
    val relocated = ScanMetadata.relocate(originals, 64L)
    val first = relocated.head.getColumns.asScala
    assert(first(0).getDictionaryPageOffset == 64L)
    assert(first(0).getFirstDataPageOffset == 64L)
    assert(first(0).getStartingPos == 64L)
    assert(first(1).getFirstDataPageOffset == 144L)
    assert(!first(1).hasDictionaryPage)
    val second = relocated(1).getColumns.get(0)
    assert(second.getDictionaryPageOffset == 184L)
    assert(second.getFirstDataPageOffset == 184L)
    assert(relocated.map(_.getRowCount) == originals.map(_.getRowCount))
    assert(dictionary.getFirstDataPageOffset == 120L)
    assert(dictionary.getDictionaryPageOffset == 100L)
    assert(plain.getFirstDataPageOffset == 500L)
    assert(other.getDictionaryPageOffset == 900L)

    // Older files have dictionary offsets without page encoding statistics.
    assert(first.forall(_.getEncodingStats == null))
    val schema = MessageTypeParser.parseMessageType(
      "message test { required int64 dictionary; required int64 plain; }")
    val output = new ByteArrayOutputStream()
    GpuParquetUtils.writeFooter(output,
      new FileMetaData(schema, Collections.emptyMap[String, String](), "test"),
      Seq(relocated.head))
    val magic = "PAR1".getBytes(StandardCharsets.US_ASCII)
    val framed = new ByteArrayOutputStream()
    framed.write(magic)
    val dataEnd = first.last.getStartingPos + first.last.getTotalSize
    framed.write(new Array[Byte](dataEnd.toInt - magic.length))
    framed.write(output.toByteArray)
    BytesUtils.writeIntLittleEndian(framed, output.size())
    framed.write(magic)
    val reread = ParquetCachedBatchFiles.readFooter(
      ParquetCachedBatchFiles.fromBytes(framed.toByteArray)).getBlocks.get(0).getColumns.asScala
    // Parquet's converter may omit dictionary offsets without encoding stats. Both scan and
    // cache copies must still start at the dictionary page, not at the first data page.
    assert(reread(0).getStartingPos == 64L)
    assert(reread(1).getStartingPos == 144L)
  }

  @scala.annotation.nowarn("msg=method getPath in class ColumnChunkMetaData is deprecated")
  private def column(path: String*): ColumnChunkMetaData = {
    val result = mock(classOf[ColumnChunkMetaData])
    when(result.getPath).thenReturn(ColumnPath.get(path: _*))
    when(result.getTotalUncompressedSize).thenReturn(32L)
    result
  }

  for ((schema, selected) <- Seq(
        ("optional int32 a.b;", Seq(1)),
        ("optional group a { optional int32 b; }", Seq(0)),
        ("optional group a.b { optional int32 c; }", Seq(2)),
        ("optional group a { optional int32 b.c; }", Seq(3)))) {
    test(s"clip dotted path components: $schema") {
      val columns = Seq(column("a", "b"), column("a.b"),
        column("a.b", "c"), column("a", "b.c"), column("unrelated"))
      val block = new BlockMetaData()
      block.setRowCount(13L)
      columns.foreach(block.addColumn)
      val readSchema = MessageTypeParser.parseMessageType(s"message root { $schema }")
      val clipped = GpuParquetUtils.clipBlocksToSchema(
        readSchema, Collections.singletonList(block))
      assert(clipped.length == 1)
      assert(clipped.head.getRowCount == 13L)
      assert(clipped.head.getColumns.asScala.toSeq == selected.map(columns))
      assert(clipped.head.getTotalByteSize == 32L)
      assert(block.getColumns.asScala.toSeq == columns)
    }
  }

  for (nested <- Seq(false, true)) {
    test(s"field-ID clipping excludes case-distinct physical siblings: nested=$nested") {
      val id = new MetadataBuilder().putLong("parquet.field.id", 1).build()
      val fields = "optional int32 A = 5; optional int32 a = 1;"
      val physicalFields = if (nested) s"optional group s { $fields }" else fields
      val fileSchema = MessageTypeParser.parseMessageType(s"message root { $physicalFields }")
      val requested = StructType(Seq(StructField("x", IntegerType, metadata = id)))
      val readSchema = if (nested) StructType(Seq(StructField("s", requested))) else requested
      val clippedSchema = ParquetSchemaUtils.clipParquetSchema(
        fileSchema, readSchema, caseSensitive = false, useFieldId = true)
      val columns = fileSchema.getPaths.asScala.map(path => column(path: _*)).toSeq
      val block = new BlockMetaData()
      block.setRowCount(2L)
      columns.foreach(block.addColumn)
      val clipped = GpuParquetUtils.clipBlocksToSchema(
        clippedSchema, Collections.singletonList(block))
      assert(clipped.head.getColumns.asScala.toSeq == Seq(columns(1)))
      assert(clipped.head.getRowCount == 2L)
      assert(clipped.head.getTotalByteSize == 32L)
      assert(block.getColumns.asScala.toSeq == columns)
    }
  }

  test("computeOutputSize and copyBlocksData reject negative sizes and buffer shortfall") {
    val negCompressedCol = column(
      "bad_comp", data = 104L, dictionary = 0L, bytes = -64L, uncompressedBytes = 128L)
    val negUncompressedCol = column(
      "bad_uncomp", data = 104L, dictionary = 0L, bytes = 64L, uncompressedBytes = -128L)
    val okCol = column("ok", data = 4L, dictionary = 0L, bytes = 100L, uncompressedBytes = 200L)

    val negCompressedBlock = new BlockMetaData()
    negCompressedBlock.addColumn(okCol)
    negCompressedBlock.addColumn(negCompressedCol)
    intercept[IllegalArgumentException] {
      ParquetPartitionReader.computeOutputSize(
        negCompressedBlock, CpuCompressionConfig.disabled())
    }

    val negUncompressedBlock = new BlockMetaData()
    negUncompressedBlock.addColumn(okCol)
    negUncompressedBlock.addColumn(negUncompressedCol)
    intercept[IllegalArgumentException] {
      ParquetPartitionReader.computeOutputSize(
        negUncompressedBlock, CpuCompressionConfig.disabled())
    }

    var vectoredCalls = 0
    val trackingFileIO = new RapidsFileIO {
      override def newInputFile(path: String): RapidsInputFile = new RapidsInputFile {
        override def path(): String = "memory:///malformed.parquet"
        override def getLength: Long = 256L
        override def open(): SeekableInputStream = throw new UnsupportedOperationException
        override def readVectored(
            output: HostMemoryBuffer,
            ranges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
          vectoredCalls += 1
        }
      }
      override def newOutputFile(path: String): RapidsOutputFile =
        throw new UnsupportedOperationException
    }

    class TestReader extends ParquetPartitionReaderBase {
      override def fileIO: RapidsFileIO = trackingFileIO
      override def conf: Configuration = new Configuration(false)
      override def execMetrics: Map[String, GpuMetric] = Map.empty
      override def isSchemaCaseSensitive: Boolean = true
      override def compressCfg: CpuCompressionConfig = CpuCompressionConfig.disabled()

      def copy(
          out: HostMemoryOutputStream,
          blocks: Seq[BlockMetaData]): Seq[BlockMetaData] = {
        copyBlocksData(new Path("memory:///malformed.parquet"), out, blocks, out.getPos, Map.empty)
      }
    }
    val reader = new TestReader

    withResource(HostMemoryBuffer.allocate(64, false)) { hmb =>
      val out = new HostMemoryOutputStream(hmb)
      intercept[IllegalArgumentException] {
        reader.copy(out, Seq(negCompressedBlock))
      }
      assert(vectoredCalls == 0)
      assert(out.getPos == 0L)

      // Positive column exceeding destination capacity must also fail before any I/O.
      val bigBlock = new BlockMetaData()
      bigBlock.addColumn(okCol)
      intercept[QueryExecutionException] {
        reader.copy(out, Seq(bigBlock))
      }
      assert(vectoredCalls == 0)
      assert(out.getPos == 0L)
    }
  }
}
