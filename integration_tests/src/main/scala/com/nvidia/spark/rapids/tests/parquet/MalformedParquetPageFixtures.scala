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

package com.nvidia.spark.rapids.tests.parquet

import java.io.ByteArrayOutputStream
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.util.Collections

import org.apache.hadoop.fs.Path
import org.apache.parquet.bytes.{BytesInput, HeapByteBufferAllocator}
import org.apache.parquet.column.{Encoding, ParquetProperties}
import org.apache.parquet.column.statistics.Statistics
import org.apache.parquet.column.values.delta.DeltaBinaryPackingValuesWriterForInteger
import org.apache.parquet.hadoop.{ParquetFileWriter, ParquetWriter}
import org.apache.parquet.hadoop.ParquetFileWriter.Mode
import org.apache.parquet.hadoop.metadata.CompressionCodecName
import org.apache.parquet.hadoop.util.HadoopOutputFile
import org.apache.parquet.io.{OutputFile, PositionOutputStream}
import org.apache.parquet.schema.{MessageType, Types}
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName

import org.apache.spark.sql.SparkSession

/** Runtime-generated regression inputs for Spark 3.5.10 Parquet page validation. */
object MalformedParquetPageFixtures {
  private case class PageSpec(
      valueCount: Int,
      encoding: Encoding,
      payload: Array[Byte])

  private case class Fixture(
      primitiveType: PrimitiveTypeName,
      malformedPage: PageSpec)

  private val validPrefixRowCount = 4

  private val fixtureBuilders: Map[String, () => Fixture] = Map(
    // DELTA_BINARY_PACKED header validation (commit 8d5884da95)
    "delta_binary_packed_oversized_block_size" -> (() => Fixture(
      PrimitiveTypeName.INT32,
      PageSpec(100, Encoding.DELTA_BINARY_PACKED, packedHeader(1 << 30, 1, 1))
    )),
    "delta_binary_packed_invalid_miniblock_count" -> (() => Fixture(
      PrimitiveTypeName.INT32,
      PageSpec(100, Encoding.DELTA_BINARY_PACKED, packedHeader(128, 256, 1))
    )),
    "delta_binary_packed_negative_total_count" -> (() => Fixture(
      PrimitiveTypeName.INT32,
      PageSpec(100, Encoding.DELTA_BINARY_PACKED, packedHeader(128, 4, -1))
    )),

    // RLE / bit-packed group count and varint validation (commit 4e61adcec2)
    "rle_packed_overflowing_group_count" -> (() => Fixture(
      PrimitiveTypeName.BOOLEAN,
      PageSpec(1024, Encoding.RLE, frame(groupData(1 << 28)))
    )),
    "rle_packed_group_count_exceeds_bytes" -> (() => Fixture(
      PrimitiveTypeName.BOOLEAN,
      PageSpec(1024, Encoding.RLE, frame(groupData(1 << 27)))
    )),
    "rle_run_exceeds_page_value_count" -> (() => Fixture(
      PrimitiveTypeName.BOOLEAN,
      PageSpec(1024, Encoding.RLE, frame(repeatedData(1 << 20, 1)))
    )),
    "rle_truncated_varint_header" -> (() => Fixture(
      PrimitiveTypeName.BOOLEAN,
      PageSpec(1024, Encoding.RLE, frame(Array(0x80.toByte)))
    )),

    // DELTA_BYTE_ARRAY prefix and count validation (SPARK-59352, SPARK-59812)
    "delta_byte_array_oversized_prefix" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        2,
        Encoding.DELTA_BYTE_ARRAY,
        combineTwoIntStreams(Array(0, 65536), Array("ab", "")))
    )),
    "delta_byte_array_off_by_one_prefix" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        2,
        Encoding.DELTA_BYTE_ARRAY,
        combineTwoIntStreams(Array(0, 3), Array("ab", "")))
    )),
    "delta_byte_array_negative_prefix" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        2,
        Encoding.DELTA_BYTE_ARRAY,
        combineTwoIntStreams(Array(0, -1), Array("ab", "cd")))
    )),
    "delta_byte_array_prefix_suffix_count_mismatch" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        3,
        Encoding.DELTA_BYTE_ARRAY,
        combineTwoIntStreams(Array(0, 1), Array("ab", "c", "d")))
    )),

    // DELTA_LENGTH_BYTE_ARRAY length validation (SPARK-59812)
    "delta_length_byte_array_negative_length" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        3,
        Encoding.DELTA_LENGTH_BYTE_ARRAY,
        combineIntsAndBytes(Array(2, -1, 3), utf8("abcd")))
    )),
    "delta_length_byte_array_oversized_length" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        2,
        Encoding.DELTA_LENGTH_BYTE_ARRAY,
        combineIntsAndBytes(Array(2, Int.MaxValue), utf8("abcd")))
    )),
    "delta_length_byte_array_fewer_lengths_than_values" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        3,
        Encoding.DELTA_LENGTH_BYTE_ARRAY,
        combineIntsAndBytes(Array(2, 2), utf8("abcd")))
    )),

    // PLAIN length and short-page validation (SPARK-59812)
    "plain_binary_negative_length" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        2,
        Encoding.PLAIN,
        concat(littleEndianInt(4), utf8("abcd"), littleEndianInt(-1), utf8("zzzz")))
    )),
    "plain_binary_oversized_length" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        1,
        Encoding.PLAIN,
        concat(littleEndianInt(Int.MaxValue), utf8("ab")))
    )),
    "plain_int32_truncated_page" -> (() => Fixture(
      PrimitiveTypeName.INT32,
      PageSpec(
        3,
        Encoding.PLAIN,
        concat(littleEndianInt(1), littleEndianInt(2)))
    ))
  )

  private val skipFixtureBuilders: Map[String, () => Fixture] = Map(
    // Column-index row-range skip cases: 4 rows where id = [0, 1] in page 0 and [10, 11] in page 1.
    // Querying `WHERE id >= 10` skips the first 2 rows of the single `value` page.
    "skip_plain_binary_negative_length" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        4,
        Encoding.PLAIN,
        concat(
          littleEndianInt(4), utf8("abcd"),
          littleEndianInt(-12), utf8("zzzz"),
          littleEndianInt(2), utf8("ok"),
          littleEndianInt(2), utf8("hi")))
    )),
    "skip_plain_int32_short_page" -> (() => Fixture(
      PrimitiveTypeName.INT32,
      PageSpec(4, Encoding.PLAIN, littleEndianInt(1))
    )),
    "skip_delta_byte_array_oversized_prefix" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        4,
        Encoding.DELTA_BYTE_ARRAY,
        combineTwoIntStreams(Array(0, 65536, 0, 0), Array("ab", "", "ok", "hi")))
    )),
    "skip_delta_length_byte_array_negative_length" -> (() => Fixture(
      PrimitiveTypeName.BINARY,
      PageSpec(
        4,
        Encoding.DELTA_LENGTH_BYTE_ARRAY,
        combineIntsAndBytes(Array(2, -1, 2, 2), utf8("abokhi")))
    ))
  )

  def caseNames(): Array[String] = fixtureBuilders.keys.toArray.sorted

  def skipCaseNames(): Array[String] = skipFixtureBuilders.keys.toArray.sorted

  def writeCase(session: SparkSession, outputPath: String, caseName: String): String = {
    val fixture = fixtureBuilders.getOrElse(
      caseName, throw new IllegalArgumentException(s"Unknown fixture case: $caseName"))()
    writeSingleColumnPages(
      session, outputPath, fixture.primitiveType, Seq(fixture.malformedPage))
  }

  def writeValidThenMalformedCase(
      session: SparkSession,
      outputPath: String,
      caseName: String): String = {
    val fixture = fixtureBuilders.getOrElse(
      caseName, throw new IllegalArgumentException(s"Unknown fixture case: $caseName"))()
    val validPage = validPrefixPage(fixture.primitiveType)
    writeSingleColumnPages(
      session, outputPath, fixture.primitiveType, Seq(validPage, fixture.malformedPage))
  }

  def writeValidFileForCase(
      session: SparkSession,
      outputPath: String,
      caseName: String): String = {
    val fixture = fixtureBuilders.getOrElse(
      caseName, throw new IllegalArgumentException(s"Unknown fixture case: $caseName"))()
    val validPage = validPrefixPage(fixture.primitiveType)
    writeSingleColumnPages(
      session, outputPath, fixture.primitiveType, Seq(validPage))
  }

  def writeValidLargeFileForCase(
      session: SparkSession,
      outputPath: String,
      caseName: String): String = {
    val fixture = fixtureBuilders.getOrElse(
      caseName, throw new IllegalArgumentException(s"Unknown fixture case: $caseName"))()
    val validPage = validPrefixPage(fixture.primitiveType)
    writeSingleColumnPages(
      session, outputPath, fixture.primitiveType, Seq.fill(4)(validPage))
  }

  def writeValidSmallFileForCase(
      session: SparkSession,
      outputPath: String,
      caseName: String): String = {
    val fixture = fixtureBuilders.getOrElse(
      caseName, throw new IllegalArgumentException(s"Unknown fixture case: $caseName"))()
    val smallPage = validSingleRowPage(fixture.primitiveType)
    writeSingleColumnPages(
      session, outputPath, fixture.primitiveType, Seq(smallPage))
  }

  def fileLength(session: SparkSession, filePath: String): Long = {
    val path = new Path(filePath)
    val conf = session.sessionState.newHadoopConf()
    path.getFileSystem(conf).getFileStatus(path).getLen
  }

  def writeSkipCase(session: SparkSession, outputPath: String, caseName: String): String = {
    val fixture = skipFixtureBuilders.getOrElse(
      caseName, throw new IllegalArgumentException(s"Unknown skip fixture case: $caseName"))()
    val idField = Types.required(PrimitiveTypeName.INT32).named("id")
    val valueField = Types.required(fixture.primitiveType).named("value")
    val schema = new MessageType("page_skip_validation", idField, valueField)
    val idDescriptor = schema.getColumns.get(0)
    val valueDescriptor = schema.getColumns.get(1)
    val path = prepareOutputPath(session, outputPath)

    val idPage0 = concat(littleEndianInt(0), littleEndianInt(1))
    val idStats0: Statistics[_] = Statistics.createStats(idField)
    idStats0.updateStats(0)
    idStats0.updateStats(1)

    val idPage1 = concat(littleEndianInt(10), littleEndianInt(11))
    val idStats1: Statistics[_] = Statistics.createStats(idField)
    idStats1.updateStats(10)
    idStats1.updateStats(11)

    val valueStats: Statistics[_] = Statistics.createStats(valueField)
    val rowCount = fixture.malformedPage.valueCount

    withFileWriter(session, schema, path) { writer =>
      writer.start()
      writer.startBlock(rowCount)

      writer.startColumn(idDescriptor, rowCount, CompressionCodecName.UNCOMPRESSED)
      writer.writeDataPage(
        2, idPage0.length, BytesInput.from(idPage0), idStats0, 2L,
        Encoding.RLE, Encoding.RLE, Encoding.PLAIN)
      writer.writeDataPage(
        2, idPage1.length, BytesInput.from(idPage1), idStats1, 2L,
        Encoding.RLE, Encoding.RLE, Encoding.PLAIN)
      writer.endColumn()

      writer.startColumn(valueDescriptor, rowCount, CompressionCodecName.UNCOMPRESSED)
      writer.writeDataPage(
        rowCount,
        fixture.malformedPage.payload.length,
        BytesInput.from(fixture.malformedPage.payload),
        valueStats,
        rowCount.toLong,
        Encoding.RLE,
        Encoding.RLE,
        fixture.malformedPage.encoding)
      writer.endColumn()

      writer.endBlock()
    }
    outputPath
  }

  private def writeSingleColumnPages(
      session: SparkSession,
      outputPath: String,
      primitiveType: PrimitiveTypeName,
      pages: Seq[PageSpec]): String = {
    val field = Types.required(primitiveType).named("value")
    val schema = new MessageType("page_validation", field)
    val descriptor = schema.getColumns.get(0)
    val path = prepareOutputPath(session, outputPath)
    val totalValues = pages.map(_.valueCount.toLong).sum

    withFileWriter(session, schema, path) { writer =>
      writer.start()
      writer.startBlock(totalValues)
      writer.startColumn(descriptor, totalValues, CompressionCodecName.UNCOMPRESSED)
      pages.foreach { page =>
        val stats: Statistics[_] = Statistics.createStats(field)
        writer.writeDataPage(
          page.valueCount,
          page.payload.length,
          BytesInput.from(page.payload),
          stats,
          page.valueCount.toLong,
          Encoding.RLE,
          Encoding.RLE,
          page.encoding)
      }
      writer.endColumn()
      writer.endBlock()
    }
    outputPath
  }

  private def withFileWriter[T](
      session: SparkSession,
      schema: MessageType,
      path: Path)(body: ParquetFileWriter => T): T = {
    val delegate = HadoopOutputFile.fromPath(path, session.sessionState.newHadoopConf())
    var stream: PositionOutputStream = null
    val trackedOutput = new OutputFile {
      override def create(blockSizeHint: Long): PositionOutputStream = {
        stream = delegate.create(blockSizeHint)
        stream
      }
      override def createOrOverwrite(blockSizeHint: Long): PositionOutputStream = {
        stream = delegate.createOrOverwrite(blockSizeHint)
        stream
      }
      override def supportsBlockSize(): Boolean = delegate.supportsBlockSize()
      override def defaultBlockSize(): Long = delegate.defaultBlockSize()
      override def getPath(): String = delegate.getPath()
    }
    var ended = false
    var primary: Throwable = null
    try {
      val writer = new ParquetFileWriter(
        trackedOutput,
        schema,
        Mode.OVERWRITE,
        ParquetWriter.DEFAULT_BLOCK_SIZE.toLong,
        ParquetWriter.MAX_PADDING_SIZE_DEFAULT,
        ParquetProperties.DEFAULT_COLUMN_INDEX_TRUNCATE_LENGTH,
        ParquetProperties.DEFAULT_STATISTICS_TRUNCATE_LENGTH,
        false)
      val result = body(writer)
      writer.end(Collections.emptyMap[String, String]())
      ended = true
      result
    } catch {
      case t: Throwable =>
        primary = t
        throw t
    } finally {
      if (!ended && stream != null) {
        try {
          stream.close()
        } catch {
          case closeErr: Throwable =>
            if (primary != null) {
              primary.addSuppressed(closeErr)
            } else {
              throw closeErr
            }
        }
      }
    }
  }

  private def prepareOutputPath(session: SparkSession, outputPath: String): Path = {
    val path = new Path(outputPath)
    val conf = session.sessionState.newHadoopConf()
    val fileSystem = path.getFileSystem(conf)
    if (path.getParent != null) {
      fileSystem.mkdirs(path.getParent)
    }
    fileSystem.delete(path, false)
    path
  }

  private def validPrefixPage(primitiveType: PrimitiveTypeName): PageSpec = primitiveType match {
    case PrimitiveTypeName.INT32 =>
      PageSpec(
        validPrefixRowCount,
        Encoding.PLAIN,
        concat(
          littleEndianInt(10),
          littleEndianInt(20),
          littleEndianInt(30),
          littleEndianInt(40)))
    case PrimitiveTypeName.BOOLEAN =>
      // PLAIN boolean bits LSB-first: [true, false, true, false] => 0b00000101 = 0x05.
      PageSpec(validPrefixRowCount, Encoding.PLAIN, Array[Byte](0x05))
    case PrimitiveTypeName.BINARY =>
      PageSpec(
        validPrefixRowCount,
        Encoding.PLAIN,
        concat(
          littleEndianInt(2), utf8("v0"),
          littleEndianInt(2), utf8("v1"),
          littleEndianInt(2), utf8("v2"),
          littleEndianInt(2), utf8("v3")))
    case other =>
      throw new IllegalArgumentException(s"Unsupported valid prefix type: $other")
  }

  private def validSingleRowPage(primitiveType: PrimitiveTypeName): PageSpec = primitiveType match {
    case PrimitiveTypeName.INT32 =>
      PageSpec(1, Encoding.PLAIN, littleEndianInt(99))
    case PrimitiveTypeName.BOOLEAN =>
      PageSpec(1, Encoding.PLAIN, Array[Byte](0x01))
    case PrimitiveTypeName.BINARY =>
      PageSpec(1, Encoding.PLAIN, concat(littleEndianInt(1), utf8("s")))
    case other =>
      throw new IllegalArgumentException(s"Unsupported valid single-row type: $other")
  }

  private def utf8(value: String): Array[Byte] = value.getBytes(StandardCharsets.UTF_8)

  private def encodeInts(values: Array[Int]): Array[Byte] = {
    val allocator = HeapByteBufferAllocator.getInstance()
    val writer = new DeltaBinaryPackingValuesWriterForInteger(
      128, 4, 64 * 1024, 64 * 1024, allocator)
    try {
      values.foreach(writer.writeInteger)
      val out = new ByteArrayOutputStream()
      writer.getBytes.writeAllTo(out)
      out.toByteArray
    } finally {
      writer.close()
    }
  }

  private def littleEndianInt(value: Int): Array[Byte] =
    ByteBuffer.allocate(Integer.BYTES).order(ByteOrder.LITTLE_ENDIAN).putInt(value).array()

  private def concat(parts: Array[Byte]*): Array[Byte] = {
    val out = new ByteArrayOutputStream()
    parts.foreach(bytes => out.write(bytes))
    out.toByteArray
  }

  private def writeUnsignedInt(out: ByteArrayOutputStream, value: Int): Unit = {
    var remaining = value
    while ((remaining & 0xffffff80) != 0) {
      out.write((remaining & 0x7f) | 0x80)
      remaining >>>= 7
    }
    out.write(remaining & 0x7f)
  }

  private def packedHeader(
      blockSize: Int,
      miniBlockCount: Int,
      totalCount: Int): Array[Byte] = {
    val out = new ByteArrayOutputStream()
    writeUnsignedInt(out, blockSize)
    writeUnsignedInt(out, miniBlockCount)
    writeUnsignedInt(out, totalCount)
    out.write(0)
    out.toByteArray
  }

  private def combineIntsAndBytes(values: Array[Int], data: Array[Byte]): Array[Byte] =
    concat(encodeInts(values), data)

  private def combineTwoIntStreams(
      first: Array[Int],
      text: Array[String]): Array[Byte] = {
    val raw = text.map(utf8)
    concat(encodeInts(first), encodeInts(raw.map(_.length)), raw.flatten)
  }

  private def frame(data: Array[Byte]): Array[Byte] =
    concat(littleEndianInt(data.length), data)

  private def groupData(groups: Int): Array[Byte] = {
    val out = new ByteArrayOutputStream()
    writeUnsignedInt(out, (groups << 1) | 1)
    out.write(Array[Byte](0, 0, 0, 0))
    out.toByteArray
  }

  private def repeatedData(count: Int, value: Int): Array[Byte] = {
    val out = new ByteArrayOutputStream()
    writeUnsignedInt(out, count << 1)
    out.write(value)
    out.toByteArray
  }
}
