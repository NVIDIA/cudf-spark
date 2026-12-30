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
import scala.collection.mutable.ArrayBuffer
import scala.util.Random

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric, NoopMetric, RapidsConf}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.ParquetColumnarInputFile
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.fs.Path
import org.apache.iceberg.io.{InputFile, SeekableInputStream}
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.{ByteBufferAllocator, BytesInput}
import org.apache.iceberg.shaded.org.apache.parquet.column.{ColumnDescriptor, Encoding}
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPage
import org.apache.iceberg.shaded.org.apache.parquet.format.{DataPageHeader, DictionaryPageHeader, Encoding => FormatEncoding, InvalidParquetMetadataException, PageHeader, PageType, Util}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, CompressionCodecName}
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.iceberg.shaded.org.apache.parquet.schema.Type.Repetition
import org.scalatest.funsuite.AnyFunSuite

class GpuParquetDictionaryPageReadStoreSuite extends AnyFunSuite {
  private val defaultHeaderReadBytes = 4096
  private val defaultMaxInitialReadBytes = 8 << 20
  private val defaultMaxPageBytes = 16 << 20
  private val prefixBytes = 16
  // Fills bytes around dictionary pages so reads at a wrong offset fail to decode.
  private val filler: Byte = 0x55

  private class StubIcebergFile(size: Long) extends InputFile {
    override def getLength: Long = size
    override def newStream(): SeekableInputStream =
      throw new UnsupportedOperationException("Expected readVectored")
    override def location(): String = "memory:///dictionary-test.parquet"
    override def exists(): Boolean = true
  }

  /** Serves readVectored from memory and records every requested range and output buffer. */
  private class RecordingInputFile(bytes: Array[Byte], failOnRead: Boolean = false)
    extends IcebergInputFile(new StubIcebergFile(bytes.length), OptionalLong.of(bytes.length)) {
    val reads = new ArrayBuffer[(Long, Long)]()
    private val outputs = new ArrayBuffer[HostMemoryBuffer]()

    override def readVectored(output: HostMemoryBuffer, copyRanges: JList[CopyRange]): Unit = {
      outputs += output
      copyRanges.asScala.foreach(range => reads += ((range.getInputOffset, range.getLength)))
      if (failOnRead) {
        throw new IOException("injected dictionary read failure")
      }
      copyRanges.asScala.foreach { range =>
        output.setBytes(range.getOutputOffset, bytes, Math.toIntExact(range.getInputOffset),
          Math.toIntExact(range.getLength))
      }
    }

    def allOutputsClosed: Boolean = outputs.forall(_.getRefCount == 0)
  }

  private class CountingAllocator(failRelease: Boolean = false) extends ByteBufferAllocator {
    var allocated = 0
    var released = 0

    override def allocate(size: Int): ByteBuffer = {
      allocated += 1
      ByteBuffer.allocate(size)
    }

    override def release(buffer: ByteBuffer): Unit = {
      released += 1
      if (failRelease) {
        throw new IllegalStateException(s"injected release failure $released")
      }
    }

    override def isDirect: Boolean = false

    def outstanding: Int = allocated - released
  }

  private case class Page(bytes: Array[Byte], headerSize: Int)

  private def plainInts(values: Seq[Int]): Array[Byte] = {
    val buffer = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    values.foreach(v => buffer.putInt(v))
    buffer.array()
  }

  private def compress(codec: CompressionCodecName, raw: Array[Byte]): Array[Byte] = {
    val codecs = ParquetReadOptions.builder().build().getCodecFactory
    try {
      val out = new ByteArrayOutputStream()
      codecs.getCompressor(codec).compress(BytesInput.from(raw)).writeAllTo(out)
      out.toByteArray
    } finally {
      codecs.release()
    }
  }

  private def serialize(header: PageHeader, body: Array[Byte]): Page = {
    val out = new ByteArrayOutputStream()
    Util.writePageHeader(header, out)
    val headerSize = out.size()
    out.write(body)
    Page(out.toByteArray, headerSize)
  }

  private def dictionaryPage(
      values: Seq[Int],
      codec: CompressionCodecName = CompressionCodecName.UNCOMPRESSED,
      compressedSize: Option[Int] = None,
      uncompressedSize: Option[Int] = None,
      numValues: Option[Int] = None): Page = {
    val raw = plainInts(values)
    val body = if (codec == CompressionCodecName.UNCOMPRESSED) raw else compress(codec, raw)
    val header = new PageHeader(PageType.DICTIONARY_PAGE,
      uncompressedSize.getOrElse(raw.length), compressedSize.getOrElse(body.length))
    header.setDictionary_page_header(
      new DictionaryPageHeader(numValues.getOrElse(values.size), FormatEncoding.PLAIN_DICTIONARY))
    serialize(header, body)
  }

  private def dataPage(values: Seq[Int]): Page = {
    val raw = plainInts(values)
    val header = new PageHeader(PageType.DATA_PAGE, raw.length, raw.length)
    header.setData_page_header(new DataPageHeader(values.size, FormatEncoding.PLAIN,
      FormatEncoding.RLE, FormatEncoding.RLE))
    serialize(header, raw)
  }

  private def fileWith(page: Page, trailingBytes: Int): Array[Byte] =
    Array.fill(prefixBytes)(filler) ++ page.bytes ++ Array.fill(trailingBytes)(filler)

  private def primitive(name: String): PrimitiveType =
    new PrimitiveType(Repetition.OPTIONAL, PrimitiveTypeName.INT32, name)

  private def descriptor(name: String): ColumnDescriptor =
    new ColumnDescriptor(Array(name), primitive(name), 0, 1)

  private def column(
      name: String,
      firstDataPageOffset: Long,
      dictionaryPageOffset: Long,
      totalSize: Long,
      codec: CompressionCodecName = CompressionCodecName.UNCOMPRESSED,
      encodings: Set[Encoding] = Set(Encoding.RLE_DICTIONARY, Encoding.RLE))
    : ColumnChunkMetaData = {
    ColumnChunkMetaData.get(ColumnPath.get(name), primitive(name), codec, null, encodings.asJava,
      null, firstDataPageOffset, dictionaryPageOffset, 1L, totalSize, totalSize)
  }

  /** A column whose dictionary starts at prefixBytes and is followed by data pages. */
  private def dictionaryColumn(
      page: Page,
      trailingBytes: Int,
      codec: CompressionCodecName = CompressionCodecName.UNCOMPRESSED,
      name: String = "c0",
      start: Long = prefixBytes): ColumnChunkMetaData =
    column(name, start + page.bytes.length, start, page.bytes.length + trailingBytes, codec)

  private def blockOf(columns: ColumnChunkMetaData*): BlockMetaData = {
    val block = new BlockMetaData()
    columns.foreach(block.addColumn)
    block
  }

  private def newStore(
      file: RecordingInputFile,
      allocator: CountingAllocator,
      block: BlockMetaData,
      headerReadBytes: Int = defaultHeaderReadBytes,
      maxInitialReadBytes: Int = defaultMaxInitialReadBytes,
      loadTime: GpuMetric = NoopMetric,
      maxPageBytes: Int = defaultMaxPageBytes): GpuParquetDictionaryPageReadStore = {
    val options = ParquetReadOptions.builder().withAllocator(allocator).build()
    val columnarFile = new ParquetColumnarInputFile(file, new Path(file.path()), Map.empty)
    GpuParquetDictionaryPageReadStore.factory(columnarFile, options, loadTime, headerReadBytes,
      maxInitialReadBytes, maxPageBytes).apply(block)
  }

  private def decode(page: DictionaryPage, name: String = "c0"): Seq[Int] = {
    val dictionary = page.getEncoding.initDictionary(descriptor(name), page)
    (0 to dictionary.getMaxId).map(dictionary.decodeToInt)
  }

  private def randomInts(count: Int, seed: Long): Seq[Int] = {
    val random = new Random(seed)
    Seq.fill(count)(random.nextInt())
  }

  test("loads a dictionary bounded by the first data page in one exact read") {
    val values = (0 until 100).map(_ * 7)
    val page = dictionaryPage(values)
    val file = new RecordingInputFile(fileWith(page, trailingBytes = 256))
    val allocator = new CountingAllocator()
    val loadTime = new LocalGpuMetric
    val col = dictionaryColumn(page, trailingBytes = 256)

    withResource(newStore(file, allocator, blockOf(col), loadTime = loadTime)) { store =>
      val dictionary = store.readDictionaryPage(descriptor("c0"))
      assert(dictionary.getDictionarySize == values.size)
      assert(decode(dictionary) == values)
    }
    assert(file.reads == Seq((prefixBytes.toLong, page.bytes.length.toLong)))
    assert(loadTime.value > 0L)
    assert(file.allOutputsClosed)
    assert(allocator.allocated == 1 && allocator.outstanding == 0)
  }

  test("loads a GZIP dictionary larger than the header read with a continuation read") {
    val values = randomInts(2000, seed = 17)
    val page = dictionaryPage(values, CompressionCodecName.GZIP)
    assert(page.bytes.length > 2 * 1024)
    val file = new RecordingInputFile(fileWith(page, trailingBytes = 128))
    val allocator = new CountingAllocator()
    val col = dictionaryColumn(page, trailingBytes = 128, CompressionCodecName.GZIP)

    withResource(newStore(file, allocator, blockOf(col), headerReadBytes = 1024,
        maxInitialReadBytes = 0)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(file.reads == Seq(
      (prefixBytes.toLong, 1024L),
      (prefixBytes + 1024L, page.bytes.length - 1024L)))
    assert(file.allOutputsClosed)
    assert(allocator.outstanding == 0)
  }

  test("reads the header first when the dictionary page offset is 0") {
    // Some old writers stored 0 and wrote the dictionary at firstDataPageOffset.
    val values = randomInts(300, seed = 23)
    val page = dictionaryPage(values)
    assert(page.bytes.length > 1024)
    val file = new RecordingInputFile(fileWith(page, trailingBytes = 64))
    val allocator = new CountingAllocator()
    val col = column("c0", firstDataPageOffset = prefixBytes, dictionaryPageOffset = 0L,
      totalSize = page.bytes.length + 64L)
    assert(col.getStartingPos == prefixBytes)

    withResource(newStore(file, allocator, blockOf(col), headerReadBytes = 1024)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(file.reads == Seq(
      (prefixBytes.toLong, 1024L),
      (prefixBytes + 1024L, page.bytes.length - 1024L)))
    assert(file.allOutputsClosed)
  }

  test("loads the whole body from the second read when the header fills the first read") {
    val values = randomInts(50, seed = 29)
    val page = dictionaryPage(values)
    val file = new RecordingInputFile(fileWith(page, trailingBytes = 32))
    val allocator = new CountingAllocator()
    val col = dictionaryColumn(page, trailingBytes = 32)

    withResource(newStore(file, allocator, blockOf(col), headerReadBytes = page.headerSize,
        maxInitialReadBytes = 0)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(file.reads == Seq(
      (prefixBytes.toLong, page.headerSize.toLong),
      (prefixBytes.toLong + page.headerSize, (page.bytes.length - page.headerSize).toLong)))
    assert(file.allOutputsClosed)
  }

  test("never reads past a dictionary smaller than the header read") {
    val values = (0 until 40).map(_ - 20)
    val page = dictionaryPage(values)
    assert(page.bytes.length < defaultHeaderReadBytes)
    val file = new RecordingInputFile(fileWith(page, trailingBytes = 8192))
    val allocator = new CountingAllocator()
    val col = dictionaryColumn(page, trailingBytes = 8192)

    withResource(newStore(file, allocator, blockOf(col), maxInitialReadBytes = 0)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(file.reads == Seq((prefixBytes.toLong, page.bytes.length.toLong)))
  }

  test("reads a dictionary span equal to maxInitialReadBytes in one read") {
    val values = randomInts(300, seed = 19)
    val page = dictionaryPage(values)
    val span = page.bytes.length
    assert(span > 1024)
    val col = dictionaryColumn(page, trailingBytes = 64)

    val atLimit = new RecordingInputFile(fileWith(page, trailingBytes = 64))
    withResource(newStore(atLimit, new CountingAllocator(), blockOf(col), headerReadBytes = 1024,
        maxInitialReadBytes = span)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(atLimit.reads == Seq((prefixBytes.toLong, span.toLong)))

    val belowLimit = new RecordingInputFile(fileWith(page, trailingBytes = 64))
    withResource(newStore(belowLimit, new CountingAllocator(), blockOf(col),
        headerReadBytes = 1024, maxInitialReadBytes = span - 1)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(belowLimit.reads == Seq(
      (prefixBytes.toLong, 1024L),
      (prefixBytes + 1024L, span - 1024L)))
  }

  test("rejects dictionary pages above maxPageBytes before allocating") {
    // A small GZIP page that declares an uncompressed size near the i32 maximum.
    val gzipValues = randomInts(64, seed = 53)
    val huge = dictionaryPage(gzipValues, CompressionCodecName.GZIP,
      uncompressedSize = Some(Int.MaxValue - 8))
    val hugeFile = new RecordingInputFile(fileWith(huge, 16))
    val hugeAllocator = new CountingAllocator()
    val hugeFailure = assertFailsCleanly(hugeFile, hugeAllocator,
      blockOf(dictionaryColumn(huge, 16, CompressionCodecName.GZIP)))
    assert(hugeFailure.isInstanceOf[ParquetDecodingException])
    assert(causeMessage(hugeFailure).contains("byte limit"))
    assert(hugeFile.reads == Seq((prefixBytes.toLong, huge.bytes.length.toLong)))
    assert(hugeAllocator.allocated == 0)

    // A compressed body above the limit is not fetched after the header-first read.
    val values = (0 until 100).map(_ * 3)
    val page = dictionaryPage(values)
    val bodyBytes = page.bytes.length - page.headerSize
    val bodyFile = new RecordingInputFile(fileWith(page, 16))
    val bodyAllocator = new CountingAllocator()
    val bodyFailure = assertFailsCleanly(bodyFile, bodyAllocator,
      blockOf(dictionaryColumn(page, 16)), headerReadBytes = 64, maxInitialReadBytes = 0,
      maxPageBytes = bodyBytes - 1)
    assert(bodyFailure.isInstanceOf[ParquetDecodingException])
    assert(causeMessage(bodyFailure).contains("byte limit"))
    assert(bodyFile.reads == Seq((prefixBytes.toLong, 64L)))
    assert(bodyAllocator.allocated == 0)

    // Pages exactly at the limit still load.
    val atLimit = new RecordingInputFile(fileWith(page, 16))
    withResource(newStore(atLimit, new CountingAllocator(), blockOf(dictionaryColumn(page, 16)),
        maxPageBytes = bodyBytes)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
  }

  private def assertFailsCleanly(
      file: RecordingInputFile,
      allocator: CountingAllocator,
      block: BlockMetaData,
      headerReadBytes: Int = defaultHeaderReadBytes,
      maxInitialReadBytes: Int = defaultMaxInitialReadBytes,
      name: String = "c0",
      maxPageBytes: Int = defaultMaxPageBytes): RuntimeException = {
    val loadTime = new LocalGpuMetric
    val failure = withResource(newStore(file, allocator, block, headerReadBytes,
        maxInitialReadBytes, loadTime, maxPageBytes)) { store =>
      intercept[RuntimeException](store.readDictionaryPage(descriptor(name)))
    }
    assert(file.allOutputsClosed)
    assert(allocator.outstanding == 0)
    // Load time is recorded on failure too, except for unknown columns that are never loaded.
    if (name == "c0") {
      assert(loadTime.value > 0L)
    } else {
      assert(loadTime.value == 0L)
    }
    failure
  }

  private def causeMessage(failure: Throwable): String =
    Option(failure.getCause).map(_.getMessage).getOrElse("")

  test("fails without leaking buffers on read errors and malformed metadata") {
    val values = randomInts(64, seed = 31)
    val page = dictionaryPage(values)

    val readFailure = new RecordingInputFile(fileWith(page, 16), failOnRead = true)
    val failure = assertFailsCleanly(readFailure, new CountingAllocator(),
      blockOf(dictionaryColumn(page, 16)))
    assert(failure.isInstanceOf[ParquetDecodingException])
    assert(failure.getMessage.contains("Failed to read dictionary"))
    assert(causeMessage(failure).contains("injected dictionary read failure"))
    assert(readFailure.reads.size == 1)

    // A header read shorter than the serialized page header cannot be decoded.
    val truncated = new RecordingInputFile(fileWith(page, 16))
    val truncatedFailure = assertFailsCleanly(truncated, new CountingAllocator(),
      blockOf(dictionaryColumn(page, 16)), headerReadBytes = page.headerSize - 1,
      maxInitialReadBytes = 0)
    assert(truncatedFailure.isInstanceOf[ParquetDecodingException])
    assert(truncated.reads == Seq((prefixBytes.toLong, page.headerSize - 1L)))

    Seq(
      dictionaryPage(values, compressedSize = Some(-1)),
      dictionaryPage(values, uncompressedSize = Some(-1)),
      dictionaryPage(values, numValues = Some(-1))).foreach { negative =>
      assertFailsCleanly(new RecordingInputFile(fileWith(negative, 16)),
        new CountingAllocator(), blockOf(dictionaryColumn(negative, 16))) match {
        case failure: ParquetDecodingException =>
          assert(causeMessage(failure).contains("Negative Parquet dictionary size"))
        // Newer Parquet page header readers reject some negative sizes before the store does.
        case _: InvalidParquetMetadataException =>
        case other => fail(s"Unexpected failure for a negative dictionary size: $other")
      }
    }

    // The page declares more compressed bytes than remain in the file.
    val truncatedBody = dictionaryPage(values, compressedSize = Some(values.size * 4 + 64))
    val pastEof = new RecordingInputFile(fileWith(truncatedBody, 16))
    val invalidRange = assertFailsCleanly(pastEof, new CountingAllocator(),
      blockOf(dictionaryColumn(truncatedBody, 16)))
    assert(invalidRange.isInstanceOf[ParquetDecodingException])
    assert(causeMessage(invalidRange).contains("Invalid Parquet metadata range"))
    assert(pastEof.reads == Seq((prefixBytes.toLong, truncatedBody.bytes.length.toLong)))

    // The dictionary starts past the end of the file; nothing is read.
    val startPastEof = new RecordingInputFile(fileWith(page, 16))
    val fileLength = prefixBytes + page.bytes.length + 16L
    val beyondFile = column("c0", firstDataPageOffset = fileLength + 64,
      dictionaryPageOffset = fileLength + 8, totalSize = page.bytes.length.toLong)
    val invalidStart = assertFailsCleanly(startPastEof, new CountingAllocator(),
      blockOf(beyondFile))
    assert(invalidStart.isInstanceOf[ParquetDecodingException])
    assert(causeMessage(invalidStart).contains("Invalid Parquet dictionary offset"))
    assert(startPastEof.reads.isEmpty)

    // A GZIP page that declares more bytes than it inflates to fails after allocation: GZIP
    // decompresses lazily, so the page buffer is allocated before inflating runs out of input.
    val gzipValues = randomInts(256, seed = 37)
    val oversized = dictionaryPage(gzipValues, CompressionCodecName.GZIP,
      uncompressedSize = Some(gzipValues.size * 4 + 64))
    val oversizedAllocator = new CountingAllocator()
    val inflateFailure = assertFailsCleanly(new RecordingInputFile(fileWith(oversized, 16)),
      oversizedAllocator, blockOf(dictionaryColumn(oversized, 16, CompressionCodecName.GZIP)))
    assert(inflateFailure.isInstanceOf[ParquetDecodingException])
    assert(oversizedAllocator.allocated == 1 && oversizedAllocator.released == 1)

    val unknown = new RecordingInputFile(fileWith(page, 16))
    val unknownColumn = assertFailsCleanly(unknown, new CountingAllocator(),
      blockOf(dictionaryColumn(page, 16)), name = "missing")
    assert(unknownColumn.isInstanceOf[ParquetDecodingException])
    assert(unknownColumn.getMessage.contains("unknown column"))
    assert(unknown.reads.isEmpty)
  }

  test("bounds dictionaries by their page header like Parquet, not by the chunk size") {
    val values = randomInts(300, seed = 59)
    val page = dictionaryPage(values)
    assert(page.bytes.length > 1024)

    // Old writers under-reported totalSize by the dictionary page header (PARQUET-246).
    val shortFile = new RecordingInputFile(fileWith(page, 16))
    val shortChunk = column("c0", firstDataPageOffset = prefixBytes + page.bytes.length,
      dictionaryPageOffset = prefixBytes, totalSize = page.bytes.length - 8L)
    withResource(newStore(shortFile, new CountingAllocator(), blockOf(shortChunk))) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(shortFile.reads == Seq((prefixBytes.toLong, page.bytes.length.toLong)))

    // The same short totalSize without a usable firstDataPageOffset reads the header first.
    val headerFirst = new RecordingInputFile(fileWith(page, 16))
    val noSpan = column("c0", firstDataPageOffset = prefixBytes, dictionaryPageOffset = 0L,
      totalSize = page.bytes.length - 8L)
    withResource(newStore(headerFirst, new CountingAllocator(), blockOf(noSpan),
        headerReadBytes = 1024)) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(headerFirst.reads == Seq(
      (prefixBytes.toLong, 1024L),
      (prefixBytes + 1024L, page.bytes.length - 1024L)))

    // A totalSize past the end of the file is ignored when the page itself fits.
    val longFile = new RecordingInputFile(fileWith(page, 16))
    val longChunk = column("c0", firstDataPageOffset = prefixBytes + page.bytes.length,
      dictionaryPageOffset = prefixBytes, totalSize = page.bytes.length + 1024L)
    withResource(newStore(longFile, new CountingAllocator(), blockOf(longChunk))) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }

    // A page that extends past firstDataPageOffset is completed by the continuation read.
    val overrun = new RecordingInputFile(fileWith(page, 16))
    val shortSpan = column("c0", firstDataPageOffset = prefixBytes + page.bytes.length - 8,
      dictionaryPageOffset = prefixBytes, totalSize = page.bytes.length + 16L)
    withResource(newStore(overrun, new CountingAllocator(), blockOf(shortSpan))) { store =>
      assert(decode(store.readDictionaryPage(descriptor("c0"))) == values)
    }
    assert(overrun.reads == Seq(
      (prefixBytes.toLong, page.bytes.length - 8L),
      (prefixBytes + page.bytes.length - 8L, 8L)))
  }

  test("returns null for columns or pages without a dictionary") {
    val values = randomInts(16, seed = 41)
    val page = dictionaryPage(values)
    val noDictionary = new RecordingInputFile(fileWith(page, 16))
    val plainOnly = column("c0", firstDataPageOffset = prefixBytes, dictionaryPageOffset = 0L,
      totalSize = page.bytes.length + 16L, encodings = Set(Encoding.PLAIN, Encoding.RLE))
    withResource(newStore(noDictionary, new CountingAllocator(), blockOf(plainOnly))) { store =>
      assert(store.readDictionaryPage(descriptor("c0")) == null)
    }
    assert(noDictionary.reads.isEmpty)

    val data = dataPage(values)
    val dataFile = new RecordingInputFile(fileWith(data, 16))
    val allocator = new CountingAllocator()
    withResource(newStore(dataFile, allocator, blockOf(dictionaryColumn(data, 16)))) { store =>
      assert(store.readDictionaryPage(descriptor("c0")) == null)
    }
    assert(dataFile.reads.size == 1)
    assert(dataFile.allOutputsClosed)
    assert(allocator.allocated == 0)
  }

  private def twoDictionaryStore(
      allocator: CountingAllocator): (GpuParquetDictionaryPageReadStore, Seq[Int], Seq[Int]) = {
    val first = randomInts(32, seed = 43)
    val second = randomInts(48, seed = 47)
    val firstPage = dictionaryPage(first)
    val secondPage = dictionaryPage(second)
    val bytes = Array.fill(prefixBytes)(filler) ++ firstPage.bytes ++ secondPage.bytes
    val c0 = dictionaryColumn(firstPage, trailingBytes = 0)
    val c1 = dictionaryColumn(secondPage, trailingBytes = 0, name = "c1",
      start = prefixBytes + firstPage.bytes.length)
    val store = newStore(new RecordingInputFile(bytes), allocator, blockOf(c0, c1))
    (store, first, second)
  }

  test("close releases every dictionary page buffer once") {
    val allocator = new CountingAllocator()
    val (store, first, second) = twoDictionaryStore(allocator)
    assert(decode(store.readDictionaryPage(descriptor("c0"))) == first)
    assert(decode(store.readDictionaryPage(descriptor("c1")), "c1") == second)
    assert(allocator.allocated == 2 && allocator.outstanding == 2)

    store.close()
    assert(allocator.outstanding == 0)
    store.close()
    assert(allocator.released == 2)
  }

  test("close reports the first release failure and suppresses later ones") {
    val allocator = new CountingAllocator(failRelease = true)
    val (store, _, _) = twoDictionaryStore(allocator)
    store.readDictionaryPage(descriptor("c0"))
    store.readDictionaryPage(descriptor("c1"))

    val failure = intercept[IllegalStateException](store.close())
    assert(failure.getMessage == "injected release failure 1")
    assert(failure.getSuppressed.map(_.getMessage).toSeq == Seq("injected release failure 2"))
    store.close()
    assert(allocator.released == 2)
  }

  test("dictionary read size configs enforce their bounds") {
    val headerKey = RapidsConf.ICEBERG_READ_DICTIONARY_HEADER_READ_BYTES.key
    val maxInitialKey = RapidsConf.ICEBERG_READ_DICTIONARY_MAX_INITIAL_READ_BYTES.key
    val maxPageKey = RapidsConf.ICEBERG_READ_DICTIONARY_MAX_PAGE_BYTES.key
    def conf(entries: (String, String)*): RapidsConf = new RapidsConf(entries.toMap)

    assert(conf().icebergDictionaryHeaderReadBytes == defaultHeaderReadBytes)
    assert(conf().icebergDictionaryMaxInitialReadBytes == defaultMaxInitialReadBytes)
    assert(conf().icebergDictionaryMaxPageBytes == defaultMaxPageBytes)
    assert(conf(maxPageKey -> "1").icebergDictionaryMaxPageBytes == 1)
    assert(conf(maxPageKey -> "64m").icebergDictionaryMaxPageBytes == (64 << 20))
    assert(conf(headerKey -> "1024").icebergDictionaryHeaderReadBytes == 1024)
    assert(conf(headerKey -> "2k").icebergDictionaryHeaderReadBytes == 2048)
    assert(conf(maxInitialKey -> "0").icebergDictionaryMaxInitialReadBytes == 0)
    assert(conf(maxInitialKey -> "1m").icebergDictionaryMaxInitialReadBytes == (1 << 20))
    Seq("1023", "2147483648").foreach { value =>
      intercept[IllegalArgumentException](conf(headerKey -> value).icebergDictionaryHeaderReadBytes)
    }
    Seq("-1", "2147483648").foreach { value =>
      intercept[IllegalArgumentException] {
        conf(maxInitialKey -> value).icebergDictionaryMaxInitialReadBytes
      }
    }
    Seq("0", "2147483648").foreach { value =>
      intercept[IllegalArgumentException](conf(maxPageKey -> value).icebergDictionaryMaxPageBytes)
    }
  }
}
