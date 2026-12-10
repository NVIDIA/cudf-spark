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
{"spark":["350","351","352","353","354","355","356","357","358","359"],"carryForward":"none"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg.parquet

import java.io.{ByteArrayOutputStream, IOException}
import java.util.{Collections, List => JList, OptionalLong}

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.LocalGpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.iceberg.io.{InputFile, SeekableInputStream}
import org.apache.iceberg.shaded.org.apache.parquet.column.Encoding
import org.apache.iceberg.shaded.org.apache.parquet.column.values.bloomfilter.BlockSplitBloomFilter
import org.apache.iceberg.shaded.org.apache.parquet.format.{BloomFilterAlgorithm, BloomFilterCompression, BloomFilterHash, BloomFilterHeader, SplitBlockAlgorithm, Uncompressed, Util, XxHash}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, CompressionCodecName}
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.iceberg.shaded.org.apache.parquet.schema.Type.Repetition
import org.scalatest.funsuite.AnyFunSuite

class GpuParquetBloomFilterReaderSuite extends AnyFunSuite {

  private class StubIcebergFile(size: Long) extends InputFile {
    override def getLength: Long = size
    override def newStream(): SeekableInputStream =
      throw new UnsupportedOperationException("Expected readVectored")
    override def location(): String = "memory:///bloom-test.parquet"
    override def exists(): Boolean = true
  }

  private class InMemoryBloomInputFile(
      bytes: Array[Byte],
      failOnRead: Boolean = false)
    extends IcebergInputFile(new StubIcebergFile(bytes.length), OptionalLong.of(bytes.length)) {
    var readCount = 0

    override def readVectored(
        output: HostMemoryBuffer,
        copyRanges: JList[CopyRange]): Unit = {
      readCount += 1
      if (failOnRead) {
        throw new IOException("injected bloom read failure")
      }
      copyRanges.asScala.foreach { range =>
        val srcOff = Math.toIntExact(range.getInputOffset)
        val len = Math.toIntExact(range.getLength)
        output.setBytes(range.getOutputOffset, bytes, srcOff, len)
      }
    }
  }

  private def serializedBloom(bitsetBytes: Int, insertedValue: Int): Array[Byte] = {
    val bloom = new BlockSplitBloomFilter(bitsetBytes)
    bloom.insertHash(bloom.hash(insertedValue))
    val header = new BloomFilterHeader(
      bloom.getBitsetSize,
      BloomFilterAlgorithm.BLOCK(new SplitBlockAlgorithm()),
      BloomFilterHash.XXHASH(new XxHash()),
      BloomFilterCompression.UNCOMPRESSED(new Uncompressed()))
    val out = new ByteArrayOutputStream()
    Util.writeBloomFilterHeader(header, out)
    bloom.writeTo(out)
    out.toByteArray
  }

  private def serializeHeader(header: BloomFilterHeader, trailingBytes: Int): Array[Byte] = {
    val out = new ByteArrayOutputStream()
    Util.writeBloomFilterHeader(header, out)
    out.write(new Array[Byte](trailingBytes))
    out.toByteArray
  }

  private def columnWithBloom(offset: Long, length: Option[Int] = None): ColumnChunkMetaData = {
    val primitive = new PrimitiveType(Repetition.OPTIONAL, PrimitiveTypeName.INT32, "c0")
    val column = ColumnChunkMetaData.get(
      ColumnPath.get("c0"),
      primitive,
      CompressionCodecName.UNCOMPRESSED,
      null,
      Collections.singleton(Encoding.PLAIN),
      null,
      0L, 0L, 0L, 0L, 0L)
    column.setBloomFilterOffset(offset)
    length.foreach { len =>
      try {
        val setter = classOf[ColumnChunkMetaData].getMethod("setBloomFilterLength", classOf[Int])
        setter.invoke(column, Int.box(len))
      } catch {
        case _: NoSuchMethodException => // Iceberg 1.6 does not expose bloomFilterLength
      }
    }
    column
  }

  private def newBlock(column: ColumnChunkMetaData): BlockMetaData = {
    val block = new BlockMetaData()
    block.addColumn(column)
    block
  }

  test("reads bloom filter with known length in a single read") {
    val payload = serializedBloom(bitsetBytes = 8192, insertedValue = 42)
    val prefix = 16
    val fileBytes = new Array[Byte](prefix + payload.length + 8)
    System.arraycopy(payload, 0, fileBytes, prefix, payload.length)

    val column = columnWithBloom(prefix, Some(payload.length))
    val inputFile = new InMemoryBloomInputFile(fileBytes)
    val loadTime = new LocalGpuMetric
    val reader = GpuParquetBloomFilterReader.factory(inputFile, loadTime).apply(newBlock(column))

    val bloom = reader.readBloomFilter(column)
    assert(bloom != null)
    assert(bloom.findHash(bloom.hash(42)))
    assert(!bloom.findHash(bloom.hash(43)))
    assert(loadTime.value > 0L)
    val expectedReads = if (ShimUtils.bloomFilterLength(column) > 0) 1 else 2
    assert(inputFile.readCount == expectedReads)
  }

  test("reads bloom filter with missing length fitting within 4 KiB header read") {
    val payload = serializedBloom(bitsetBytes = 256, insertedValue = 100)
    val fileBytes = new Array[Byte](8 + payload.length)
    System.arraycopy(payload, 0, fileBytes, 8, payload.length)

    val column = columnWithBloom(offset = 8L, length = None)
    val inputFile = new InMemoryBloomInputFile(fileBytes)
    val loadTime = new LocalGpuMetric
    val reader = GpuParquetBloomFilterReader.factory(inputFile, loadTime).apply(newBlock(column))

    val bloom = reader.readBloomFilter(column)
    assert(bloom != null)
    assert(bloom.findHash(bloom.hash(100)))
    assert(!bloom.findHash(bloom.hash(101)))
    assert(inputFile.readCount == 1)
    assert(loadTime.value > 0L)
  }

  test("reads bloom filter with missing length exceeding 4 KiB via two-read continuation") {
    val payload = serializedBloom(bitsetBytes = 8192, insertedValue = 777)
    val fileBytes = new Array[Byte](12 + payload.length)
    System.arraycopy(payload, 0, fileBytes, 12, payload.length)

    val column = columnWithBloom(offset = 12L, length = None)
    val inputFile = new InMemoryBloomInputFile(fileBytes)
    val reader = GpuParquetBloomFilterReader.factory(inputFile).apply(newBlock(column))

    val bloom = reader.readBloomFilter(column)
    assert(bloom != null)
    assert(bloom.findHash(bloom.hash(777)))
    assert(!bloom.findHash(bloom.hash(778)))
    assert(inputFile.readCount == 2)
  }

  test("returns null safely for malformed or unsupported bloom filter headers") {
    val validAlgo = BloomFilterAlgorithm.BLOCK(new SplitBlockAlgorithm())
    val validHash = BloomFilterHash.XXHASH(new XxHash())
    val validComp = BloomFilterCompression.UNCOMPRESSED(new Uncompressed())

    val invalidPayloads = Seq(
      serializeHeader(new BloomFilterHeader(33, validAlgo, validHash, validComp), 64),
      serializeHeader(new BloomFilterHeader(0, validAlgo, validHash, validComp), 64),
      // Compact Thrift struct containing only field 1 (numBytes = 256) and STOP, omitting unions.
      Array[Byte](0x15, 0x80.toByte, 0x04, 0x00),
      // Empty / truncated header bytes.
      Array[Byte](0x01, 0x02))

    invalidPayloads.foreach { bytes =>
      val column = columnWithBloom(offset = 0L, length = Some(bytes.length))
      val inputFile = new InMemoryBloomInputFile(bytes)
      val reader = GpuParquetBloomFilterReader.factory(inputFile).apply(newBlock(column))
      assert(reader.readBloomFilter(column) == null)
    }
  }

  test("returns null on negative offset, invalid range, and IOException without leaking") {
    val payload = serializedBloom(bitsetBytes = 256, insertedValue = 7)

    // Negative offset skips I/O altogether.
    val negCol = columnWithBloom(offset = -1L)
    val negInput = new InMemoryBloomInputFile(payload)
    assert(GpuParquetBloomFilterReader.factory(negInput).apply(newBlock(negCol))
      .readBloomFilter(negCol) == null)
    assert(negInput.readCount == 0)

    // Offset past EOF returns null.
    val oobCol = columnWithBloom(offset = payload.length + 10L)
    val oobInput = new InMemoryBloomInputFile(payload)
    assert(GpuParquetBloomFilterReader.factory(oobInput).apply(newBlock(oobCol))
      .readBloomFilter(oobCol) == null)

    // IOException during readVectored returns null and records load time.
    val errCol = columnWithBloom(offset = 0L, length = Some(payload.length))
    val errInput = new InMemoryBloomInputFile(payload, failOnRead = true)
    val loadTime = new LocalGpuMetric
    assert(GpuParquetBloomFilterReader.factory(errInput, loadTime).apply(newBlock(errCol))
      .readBloomFilter(errCol) == null)
    assert(errInput.readCount == 1)
    assert(loadTime.value > 0L)
  }
}
