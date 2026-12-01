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
{"spark":["354"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg.iceberg19x

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Paths}
import java.util.{IdentityHashMap, UUID}

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric, NoopMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream
import org.apache.hadoop.fs.{FileUtil, Path}
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.Expressions
import org.apache.iceberg.io.{InputFile, SeekableInputStream => IcebergSeekableInputStream}
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.ByteBufferAllocator
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore
import org.apache.iceberg.shaded.org.apache.parquet.compression.CompressionCodecFactory
import org.apache.iceberg.shaded.org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.iceberg.shaded.org.apache.parquet.filter2.compat.FilterCompat
import org.apache.iceberg.shaded.org.apache.parquet.filter2.predicate.FilterApi
import org.apache.iceberg.shaded.org.apache.parquet.format.{FileMetaData => FormatFileMetaData, Util}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.{GpuParquetFileReader, ParquetFileReader}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageTypeParser
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.iceberg.types.Types
import org.mockito.Mockito.{mock, verify}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.concurrent.Eventually
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.getBuilder

class ParquetFooterReadSuite
    extends AnyFunSuite with Matchers with BeforeAndAfterAll with Eventually {
  override protected def beforeAll(): Unit = {
    super.beforeAll()
    // File cache is initialized when the plugin starts, not by changing a running SQLConf.
    TrampolineUtil.cleanupAnyExistingSession()
    getBuilder().master("local[1]").appName("Iceberg footer reads")
      .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .config("spark.rapids.filecache.enabled", "true")
      .getOrCreate()
  }

  override protected def afterAll(): Unit = {
    try {
      TrampolineUtil.cleanupAnyExistingSession()
    } finally {
      super.afterAll()
    }
  }

  private def parquetBytes: Array[Byte] =
    Files.readAllBytes(Paths.get(getClass.getResource("/file-splits.parquet").toURI))

  private def framedFooter(data: Array[Byte]): Array[Byte] = {
    val length = ByteBuffer.wrap(data, data.length - 8, 4)
      .order(ByteOrder.LITTLE_ENDIAN).getInt
    MAGIC ++ data.takeRight(length + 8)
  }

  private class MemoryFile(data: Array[Byte]) extends IcebergInputFile(mock(classOf[InputFile])) {
    var opens = 0
    var closes = 0
    var bodyReads = 0
    var tailReads = 0
    val tailBuffers = ArrayBuffer.empty[HostMemoryBuffer]
    val vectorReads = ArrayBuffer.empty[Seq[CopyRange]]
    var failBodyRead = false
    var failTailRead = false
    var failOpen = false
    var failVectorRead = false
    var rejectedOffsets = Set.empty[Long]
    private val name = s"s3://test-bucket/${UUID.randomUUID()}.parquet"

    override def path(): String = name
    override def getLength: Long = data.length

    // Expose the same bytes through native Iceberg streams and PerfIO tail reads.
    override def getDelegate: InputFile = new InputFile {
      override def getLength: Long = data.length
      override def location(): String = name
      override def exists(): Boolean = true
      override def newStream(): IcebergSeekableInputStream = {
        val input = MemoryFile.this.open()
        new IcebergSeekableInputStream {
          override def getPos: Long = input.getPos
          override def seek(position: Long): Unit = input.seek(position)
          override def read(): Int = input.read()
          override def read(bytes: Array[Byte], offset: Int, length: Int): Int =
            input.read(bytes, offset, length)
          override def close(): Unit = input.close()
        }
      }
    }

    override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
      tailReads += 1
      tailBuffers += output
      if (failTailRead) throw new IOException("tail read failed")
      output.setBytes(0, data, data.length - length, length)
    }

    override def readVectored(output: HostMemoryBuffer,
        ranges: java.util.List[CopyRange]): Unit = {
      vectorReads += ranges.asScala.toVector
      if (failVectorRead ||
          ranges.asScala.exists(r => rejectedOffsets.contains(r.getInputOffset))) {
        throw new IOException("vector read failed")
      }
      ranges.asScala.foreach { range =>
        range.getLength should be > 0L
        range.getInputOffset should be >= 0L
        range.getInputOffset + range.getLength should be <= data.length.toLong
        output.setBytes(range.getOutputOffset, data, range.getInputOffset, range.getLength)
      }
    }

    override def open(): SeekableInputStream = {
      opens += 1
      if (failOpen) throw new IOException("stream open failed")
      new SeekableInputStream {
        private var position = 0
        override def getPos: Long = position
        override def seek(offset: Long): Unit = { position = offset.toInt }
        override def read(): Int = {
          val bytes = new Array[Byte](1)
          if (read(bytes, 0, 1) < 0) -1 else bytes(0) & 0xff
        }
        override def read(bytes: Array[Byte], offset: Int, length: Int): Int = {
          bodyReads += 1
          if (failBodyRead) throw new IOException("dictionary read failed")
          if (length == 0) return 0
          if (position >= data.length) return -1
          val count = math.min(length, data.length - position)
          System.arraycopy(data, position, bytes, offset, count)
          position += count
          count
        }
        override def close(): Unit = { closes += 1 }
      }
    }
  }

  for ((resource, tailReads) <- Seq("disorder-read-schema.parquet" -> 1,
      "file-splits.parquet" -> 2)) {
    test(s"footer uses $tailReads tail reads and no native reads for $resource") {
      val fixture = Paths.get(getClass.getResource(s"/$resource").toURI)
      val input = new MemoryFile(Files.readAllBytes(fixture))
      input.failBodyRead = true
      input.failOpen = true
      withResource(ParquetFileReader.open(
          GpuParquetIO.file(org.apache.iceberg.Files.localInput(fixture.toFile)))) { expected =>
        withResource(GpuParquetIO.openReader(input, new Path(input.path()),
            ParquetReadOptions.builder().build(), Map.empty)) { actual =>
          actual.getFileMetaData.getSchema shouldBe expected.getFileMetaData.getSchema
          actual.getRowGroups.asScala.map(_.getStartingPos) shouldBe
            expected.getRowGroups.asScala.map(_.getStartingPos)
          actual.getRecordCount shouldBe expected.getRecordCount
        }
      }
      input.tailReads shouldBe tailReads
      input.bodyReads shouldBe 0
      input.opens shouldBe 0
      input.closes shouldBe 0
    }
  }

  test("metadata reader preserves native bloom-filter pruning") {
    val directory = Files.createTempDirectory("iceberg-footer-bloom")
    try {
      val path = directory.resolve("data.parquet")
      val schema = MessageTypeParser.parseMessageType("message bloom { required int32 id; }")
      val groups = new SimpleGroupFactory(schema)
      withResource(ExampleParquetWriter.builder(new Path(path.toUri)).withType(schema)
          .withDictionaryEncoding(false).withBloomFilterEnabled("id", true)
          .withBloomFilterNDV("id", 100L).build()) { writer =>
        (0 until 100).foreach { id => writer.write(groups.newGroup().append("id", id)) }
      }
      val data = Files.readAllBytes(path)
      val fixture = org.apache.iceberg.Files.localInput(path.toFile)
      for (value <- Seq(50, -1)) {
        val input = new MemoryFile(data)
        val options = ParquetReadOptions.builder()
          .useStatsFilter(false).useDictionaryFilter(false).useBloomFilter(true)
          .withRecordFilter(FilterCompat.get(FilterApi.eq(
            FilterApi.intColumn("id"), Integer.valueOf(value)))).build()
        withResource(ParquetFileReader.open(GpuParquetIO.file(fixture), options)) { expected =>
          withResource(GpuParquetIO.openReader(
              input, new Path(input.path()), options, Map.empty)) { actual =>
            val block = actual.getFooter.getBlocks.get(0)
            val column = block.getColumns.get(0)
            column.getBloomFilterOffset should be > 0L
            actual.getBloomFilterDataReader(block).readBloomFilter(column) should not be null
            actual.getRowGroups.asScala.map(_.getStartingPos) shouldBe
              expected.getRowGroups.asScala.map(_.getStartingPos)
            actual.getRecordCount shouldBe (if (value == 50) 100L else 0L)
          }
        }
        input.vectorReads should not be empty
        input.bodyReads shouldBe 0
        input.opens shouldBe 0
      }
    } finally {
      FileUtil.fullyDelete(directory.toFile)
    }
  }

  test("reader initialization releases codecs if reading the footer fails") {
    val input = new MemoryFile(parquetBytes)
    input.failTailRead = true
    val codecs = mock(classOf[CompressionCodecFactory])
    val options = ParquetReadOptions.builder().withCodecFactory(codecs).build()
    intercept[IOException] {
      GpuParquetIO.openReader(input, new Path(input.path()), options, Map.empty)
    }.getMessage shouldBe "tail read failed"
    verify(codecs).release()
    input.tailReads should be > 0
    input.opens shouldBe 0
    input.closes shouldBe 0
  }

  test("metadata reader preserves native dictionary pruning") {
    val data = parquetBytes
    val fixture = org.apache.iceberg.Files.localInput(
      Paths.get(getClass.getResource("/file-splits.parquet").toURI).toFile)
    val (column, present) = withResource(ParquetFileReader.open(GpuParquetIO.file(fixture))) {
      reader =>
        val metadata = reader.getRowGroups.asScala.flatMap(_.getColumns.asScala)
          .find(c => c.hasDictionaryPage &&
            c.getPrimitiveType.getPrimitiveTypeName == PrimitiveTypeName.INT32).get
        (metadata.getPath.toDotString, metadata.getStatistics.genericGetMin.asInstanceOf[Integer])
    }
    for (value <- Seq(present, Integer.valueOf(Int.MinValue))) {
      val input = new MemoryFile(data)
      val options = ParquetReadOptions.builder()
        .useStatsFilter(false).useDictionaryFilter(true).useBloomFilter(false)
        .withRecordFilter(FilterCompat.get(FilterApi.eq(FilterApi.intColumn(column), value)))
        .build()
      withResource(ParquetFileReader.open(GpuParquetIO.file(fixture), options)) { expected =>
        withResource(GpuParquetIO.openReader(
            input, new Path(input.path()), options, Map.empty)) { actual =>
          actual.getFooter.getBlocks.size() shouldBe expected.getFooter.getBlocks.size()
          actual.getRowGroups.asScala.map(_.getStartingPos) shouldBe
            expected.getRowGroups.asScala.map(_.getStartingPos)
          actual.getRecordCount shouldBe expected.getRecordCount
          if (value == present) {
            actual.getRecordCount should be > 0L
          } else {
            actual.getRecordCount shouldBe 0L
          }
        }
      }
      input.vectorReads should not be empty
      input.bodyReads shouldBe 0
      input.opens shouldBe 0
    }
  }

  test("prefetched footer preserves split filtering and dictionary contents") {
    val data = parquetBytes
    for (options <- Seq(ParquetReadOptions.builder().build(),
        ParquetReadOptions.builder().withRange(0, data.length / 2).build())) {
      val input = new MemoryFile(data)
      val fixture = org.apache.iceberg.Files.localInput(
        Paths.get(getClass.getResource("/file-splits.parquet").toURI).toFile)
      withResource(ParquetFileReader.open(GpuParquetIO.file(fixture), options)) {
        expected =>
          withResource(GpuParquetIO.openReader(
              input, new Path(input.path()), options, Map.empty)) { actual =>
            actual.getRowGroups.asScala.map(_.getStartingPos) shouldBe
              expected.getRowGroups.asScala.map(_.getStartingPos)
            actual.getRecordCount shouldBe expected.getRecordCount
            input.bodyReads shouldBe 0
            input.tailReads should be > 0
            val columns = actual.getFileMetaData.getSchema.getColumns.asScala
            var dictionaryCount = 0
            actual.getRowGroups.asScala.zipWithIndex.foreach { case (block, index) =>
              val dictionaries: DictionaryPageReadStore = actual.getDictionaryReader(block)
              val expectedDictionaries: DictionaryPageReadStore =
                expected.getDictionaryReader(index)
              withResource(Seq(dictionaries, expectedDictionaries)) { _ =>
                columns.foreach { column =>
                  val page = dictionaries.readDictionaryPage(column)
                  val expectedPage = expectedDictionaries.readDictionaryPage(column)
                  if (expectedPage == null) {
                    page shouldBe null
                  } else {
                    dictionaryCount += 1
                    val bytes = new ByteArrayOutputStream
                    val expectedBytes = new ByteArrayOutputStream
                    page.getBytes.writeAllTo(bytes)
                    expectedPage.getBytes.writeAllTo(expectedBytes)
                    bytes.toByteArray shouldBe expectedBytes.toByteArray
                  }
                }
              }
            }
            dictionaryCount should be > 0
            input.vectorReads should not be empty
            input.bodyReads shouldBe 0
          }
      }
      input.closes shouldBe input.opens
    }
  }

  test("reader initialization releases codecs when dictionary vector reads fail") {
    val input = new MemoryFile(parquetBytes)
    val column = withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), Map.empty)) { reader =>
      reader.getRowGroups.asScala.flatMap(_.getColumns.asScala)
        .find(c => c.hasDictionaryPage &&
          c.getPrimitiveType.getPrimitiveTypeName == PrimitiveTypeName.INT32)
        .get.getPath.toDotString
    }
    input.opens shouldBe 0
    input.closes shouldBe 0
    input.failVectorRead = true
    val codecs = mock(classOf[CompressionCodecFactory])
    val options = ParquetReadOptions.builder()
      .useStatsFilter(false).useDictionaryFilter(true).useBloomFilter(false)
      .withRecordFilter(FilterCompat.get(FilterApi.eq(
        FilterApi.intColumn(column), Integer.valueOf(0))))
      .withCodecFactory(codecs)
      .build()
    val failure = intercept[Exception] {
      GpuParquetIO.openReader(input, new Path(input.path()), options, Map.empty)
    }
    Iterator.iterate[Throwable](failure)(_.getCause).takeWhile(_ != null)
      .exists(_.getMessage == "vector read failed") shouldBe true
    verify(codecs).release()
    input.opens shouldBe 0
    input.closes shouldBe 0
  }

  private def awaitCachedFooter(input: IcebergInputFile): Unit = {
    eventually(timeout(Span(30, Seconds))) {
      withResource(FileCache.get.getFooter(input)) { _.isDefined shouldBe true }
    }
  }

  private val parentFooter = {
    val field = classOf[ParquetFileReader].getDeclaredField("footer")
    field.setAccessible(true)
    field
  }

  test("getFooter repopulates the parent cache through FileCache") {
    val input = new MemoryFile(parquetBytes)
    input.failOpen = true
    input.failBodyRead = true
    val hits = new LocalGpuMetric
    val misses = new LocalGpuMetric
    val metrics: Map[String, GpuMetric] = Map(
      GpuMetric.FILECACHE_FOOTER_HITS -> hits, GpuMetric.FILECACHE_FOOTER_MISSES -> misses)
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), metrics)) { reader =>
      val original = reader.getFooter
      (parentFooter.get(reader) eq original) shouldBe true
      awaitCachedFooter(input)
      val tailReads = input.tailReads
      input.failTailRead = true
      input.failVectorRead = true
      parentFooter.set(reader, null)

      val reloaded = reader.getFooter
      (parentFooter.get(reader) eq reloaded) shouldBe true
      reloaded.getBlocks.asScala.map(b => (b.getStartingPos, b.getRowCount)) shouldBe
        original.getBlocks.asScala.map(b => (b.getStartingPos, b.getRowCount))
      reloaded.getFileMetaData.getSchema shouldBe original.getFileMetaData.getSchema
      (reader.getFileMetaData eq reloaded.getFileMetaData) shouldBe true
      (0 until 5).foreach { _ => (reader.getFooter eq reloaded) shouldBe true }
      hits.value shouldBe 1L
      misses.value shouldBe 1L
      input.tailReads shouldBe tailReads
      input.vectorReads shouldBe empty
      input.opens shouldBe 0
      input.bodyReads shouldBe 0
    }
  }

  test("failed getFooter tail reads leave the parent cache empty and can be retried") {
    val fixture = Paths.get(getClass.getResource("/disorder-read-schema.parquet").toURI)
    val input = new MemoryFile(Files.readAllBytes(fixture))
    input.failOpen = true
    input.failBodyRead = true
    input.failVectorRead = true
    // Reserve the cache entry so these loads exercise misses without asynchronous population.
    val cacheToken = FileCache.get.startFooterCache(input).get
    try {
      withResource(GpuParquetIO.openReader(input, new Path(input.path()),
          ParquetReadOptions.builder().build(), Map.empty)) { reader =>
        val original = reader.getFooter
        parentFooter.set(reader, null)
        input.failTailRead = true
        intercept[ParquetDecodingException] {
          reader.getFooter
        }.getCause.getMessage shouldBe "tail read failed"
        parentFooter.get(reader) shouldBe null

        input.failTailRead = false
        val reloaded = reader.getFooter
        (parentFooter.get(reader) eq reloaded) shouldBe true
        reloaded.getFileMetaData.getSchema shouldBe original.getFileMetaData.getSchema
        (reader.getFileMetaData eq reloaded.getFileMetaData) shouldBe true
        input.tailReads shouldBe 3
        (reader.getFooter eq reloaded) shouldBe true
        input.tailReads shouldBe 3
        all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
        input.vectorReads shouldBe empty
        input.opens shouldBe 0
        input.bodyReads shouldBe 0
      }
    } finally {
      cacheToken.cancel()
    }
  }

  test("warm footer reads hit the cache without reading the source again") {
    val input = new MemoryFile(parquetBytes)
    val hits = new LocalGpuMetric
    val misses = new LocalGpuMetric
    val hitBytes = new LocalGpuMetric
    val missBytes = new LocalGpuMetric
    val metrics: Map[String, GpuMetric] = Map(
      GpuMetric.FILECACHE_FOOTER_HITS -> hits,
      GpuMetric.FILECACHE_FOOTER_MISSES -> misses,
      GpuMetric.FILECACHE_FOOTER_HITS_SIZE -> hitBytes,
      GpuMetric.FILECACHE_FOOTER_MISSES_SIZE -> missBytes)
    val options = ParquetReadOptions.builder().build()
    val records = withResource(GpuParquetIO.openReader(
        input, new Path(input.path()), options, metrics)) { _.getRecordCount }
    records should be > 0L
    misses.value shouldBe 1L
    hits.value shouldBe 0L
    missBytes.value shouldBe framedFooter(parquetBytes).length.toLong
    val reads = input.tailReads
    reads should be > 0
    input.bodyReads shouldBe 0
    awaitCachedFooter(input)

    withResource(GpuParquetIO.openReader(input, new Path(input.path()), options, metrics)) {
      _.getRecordCount shouldBe records
    }
    hits.value shouldBe 1L
    misses.value shouldBe 1L
    hitBytes.value shouldBe missBytes.value
    input.tailReads shouldBe reads
    input.bodyReads shouldBe 0
    input.opens shouldBe 0
    input.closes shouldBe 0
  }

  test("failed tail reads release the cache token and can be retried") {
    val input = new MemoryFile(parquetBytes)
    input.failTailRead = true
    val misses = new LocalGpuMetric
    val metrics: Map[String, GpuMetric] = Map(GpuMetric.FILECACHE_FOOTER_MISSES -> misses)
    val options = ParquetReadOptions.builder().build()
    intercept[IOException] {
      GpuParquetIO.openReader(input, new Path(input.path()), options, metrics)
    }.getMessage shouldBe "tail read failed"
    input.opens shouldBe 0
    withResource(FileCache.get.getFooter(input)) { _.isDefined shouldBe false }

    input.failTailRead = false
    withResource(GpuParquetIO.openReader(input, new Path(input.path()), options, metrics)) {
      _.getRecordCount should be > 0L
    }
    misses.value shouldBe 2L
    awaitCachedFooter(input)
    input.opens shouldBe 0
    input.closes shouldBe 0
  }

  test("footer buffers are released before reader close and getters need no source reads") {
    val fixture = Paths.get(getClass.getResource("/disorder-read-schema.parquet").toURI)
    val input = new MemoryFile(Files.readAllBytes(fixture))
    input.failOpen = true
    input.failBodyRead = true
    val hits = new LocalGpuMetric
    val misses = new LocalGpuMetric
    val metrics: Map[String, GpuMetric] = Map(
      GpuMetric.FILECACHE_FOOTER_HITS -> hits, GpuMetric.FILECACHE_FOOTER_MISSES -> misses)
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), metrics)) { reader =>
      val footer = reader.getFooter
      val metadata = reader.getFileMetaData
      input.tailReads shouldBe 1
      awaitCachedFooter(input)
      eventually(timeout(Span(10, Seconds))) {
        all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
      }
      input.failTailRead = true
      input.failVectorRead = true
      (0 until 5).foreach { _ =>
        (reader.getFooter eq footer) shouldBe true
        (reader.getFileMetaData eq metadata) shouldBe true
      }
      misses.value shouldBe 1L
      hits.value shouldBe 0L
      withResource(GpuParquetIO.openReader(input, new Path(input.path()),
          ParquetReadOptions.builder().build(), metrics)) { cached =>
        cached.getFooter.getBlocks.asScala.map(b => (b.getStartingPos, b.getRowCount)) shouldBe
          footer.getBlocks.asScala.map(b => (b.getStartingPos, b.getRowCount))
        cached.getFileMetaData.getSchema shouldBe metadata.getSchema
      }
      hits.value shouldBe 1L
      misses.value shouldBe 1L
      input.tailReads shouldBe 1
      input.vectorReads shouldBe empty
      input.opens shouldBe 0
      input.bodyReads shouldBe 0
    }
  }

  private val filterSchema = new Schema(
    Types.NestedField.required(1, "id", Types.IntegerType.get()),
    Types.NestedField.required(2, "other", Types.IntegerType.get()),
    Types.NestedField.required(3, "bloom_only", Types.IntegerType.get()))

  private def pruningBytes(dictionary: Boolean, rows: Int = 100,
      distinct: Int = 5, bloomNDV: Long = 10,
      rowGroupBytes: Long = 128 * 1024 * 1024): Array[Byte] = {
    val directory = Files.createTempDirectory("iceberg-pruning-ranges")
    try {
      val path = directory.resolve("data.parquet")
      val schema = MessageTypeParser.parseMessageType(
        "message pruning { required int32 id = 1; required int32 other = 2; " +
          "required int32 bloom_only = 3; }")
      val groups = new SimpleGroupFactory(schema)
      withResource(ExampleParquetWriter.builder(new Path(path.toUri)).withType(schema)
          .withRowGroupSize(rowGroupBytes)
          .withDictionaryEncoding(dictionary)
          .withDictionaryEncoding("bloom_only", false)
          .withBloomFilterEnabled("id", true).withBloomFilterNDV("id", bloomNDV)
          .withBloomFilterEnabled("other", true).withBloomFilterNDV("other", bloomNDV)
          .withBloomFilterEnabled("bloom_only", true).withBloomFilterNDV("bloom_only", bloomNDV)
          .build()) { writer =>
        (0 until rows).foreach { i =>
          writer.write(groups.newGroup().append("id", i % distinct * 2)
            .append("other", i % distinct * 2 + 20).append("bloom_only", i % distinct * 2 + 40))
        }
      }
      Files.readAllBytes(path)
    } finally {
      FileUtil.fullyDelete(directory.toFile)
    }
  }

  private def rewriteFooter(data: Array[Byte])(
      edit: FormatFileMetaData => Unit): Array[Byte] = {
    val length = ByteBuffer.wrap(data, data.length - 8, 4)
      .order(ByteOrder.LITTLE_ENDIAN).getInt
    val metadata = Util.readFileMetaData(new ByteArrayInputStream(
      data, data.length - 8 - length, length))
    edit(metadata)
    val footer = new ByteArrayOutputStream
    Util.writeFileMetaData(metadata, footer)
    data.take(data.length - 8 - length) ++ footer.toByteArray ++
      ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(footer.size()).array() ++ MAGIC
  }

  test("footer and dictionary caches avoid repeated reads and decoding") {
    val input = new MemoryFile(pruningBytes(dictionary = true))
    input.failOpen = true
    val misses = new LocalGpuMetric
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), Map(GpuMetric.FILECACHE_FOOTER_MISSES -> misses))) {
      base =>
        val reader = base.asInstanceOf[GpuParquetFileReader]
        val footer = reader.getFooter
        val fileMeta = reader.getFileMetaData
        val tails = input.tailReads
        (0 until 5).foreach { _ =>
          (reader.getFooter eq footer) shouldBe true
          (reader.getFileMetaData eq fileMeta) shouldBe true
        }
        input.tailReads shouldBe tails
        misses.value shouldBe 1L
        val predicate = Expressions.and(Expressions.equal("id", Int.box(2)),
          Expressions.equal("other", Int.box(22)))
        reader.setFilterColumns(filterSchema, fileMeta.getSchema, predicate, true)
        val block = reader.getRowGroups.get(0)
        val dictionaries: DictionaryPageReadStore = reader.getDictionaryReader(block)
        (reader.getDictionaryReader(0) eq dictionaries) shouldBe true
        val columns = fileMeta.getSchema.getColumns.asScala
        val first = dictionaries.readDictionaryPage(columns.head)
        first should not be null
        input.vectorReads.exists(_.size == 2) shouldBe true
        val reads = input.vectorReads.size
        (dictionaries.readDictionaryPage(columns.head) eq first) shouldBe true
        dictionaries.readDictionaryPage(columns(1)) should not be null
        input.vectorReads.size shouldBe reads
        withResource(dictionaries) { _ => () }
        (reader.getDictionaryReader(block) eq dictionaries) shouldBe false
        reader.releaseRowGroup(block)
        val reloaded: DictionaryPageReadStore = reader.getDictionaryReader(block)
        reloaded.readDictionaryPage(columns.head) should not be null
    }
    input.opens shouldBe 0
  }

  for (dictionary <- Seq(true, false)) {
    test(s"Iceberg pruning batches ranges and preserves short circuiting: dictionary=$dictionary") {
      val input = new MemoryFile(pruningBytes(dictionary))
      input.failOpen = true
      withResource(GpuParquetIO.openReader(input, new Path(input.path()),
          ParquetReadOptions.builder().build(), Map.empty)) { reader =>
        val schema = reader.getFileMetaData.getSchema
        val statsReject = ShimUtils.rowGroupFilter(reader, filterSchema, schema,
          Expressions.equal("id", Int.box(-1)), true, NoopMetric)
        statsReject.test(0) shouldBe false
        input.vectorReads shouldBe empty
        val filter = Expressions.and(Expressions.equal("id", Int.box(3)),
          Expressions.and(Expressions.equal("other", Int.box(23)),
            Expressions.equal("bloom_only", Int.box(43))))
        val shouldRead = ShimUtils.rowGroupFilter(reader, filterSchema, schema, filter, true,
          NoopMetric)
        shouldRead.test(0) shouldBe false
        if (dictionary) {
          input.vectorReads.exists(_.size == 2) shouldBe true
        } else {
          input.vectorReads.size shouldBe 1 // Adjacent blooms share one bounded read-ahead range.
        }
        val bloomStart = reader.getRowGroups.get(0).getColumns.asScala
          .map(_.getBloomFilterOffset).filter(_ >= 0).min
        if (dictionary) {
          all(input.vectorReads.flatten.map(_.getInputOffset)) should be < bloomStart
        } else {
          all(input.vectorReads.flatten.map(_.getInputOffset)) should be >= bloomStart
        }
      }
      input.opens shouldBe 0
    }
  }

  test("bloom readers cache successful reads and handle missing lengths conservatively") {
    val data = rewriteFooter(pruningBytes(dictionary = false, bloomNDV = 100000)) { footer =>
      footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach(
        _.getMeta_data.unsetBloom_filter_length()))
    }
    val input = new MemoryFile(data)
    input.failOpen = true
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), Map.empty)) { reader =>
      val block = reader.getRowGroups.get(0)
      val column = block.getColumns.get(0)
      val blooms = reader.getBloomFilterDataReader(block)
      (reader.getBloomFilterDataReader(0) eq blooms) shouldBe true
      val first = blooms.readBloomFilter(column)
      first should not be null
      val reads = input.vectorReads.size
      reads should be >= 2
      (blooms.readBloomFilter(column) eq first) shouldBe true
      input.vectorReads.size shouldBe reads
      first.findHash(first.hash(2)) shouldBe true
    }
    val truncated = rewriteFooter(data) { footer =>
      footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach(
        _.getMeta_data.setBloom_filter_length(1)))
    }
    val broken = new MemoryFile(truncated)
    withResource(GpuParquetIO.openReader(broken, new Path(broken.path()),
        ParquetReadOptions.builder().build(), Map.empty)) { reader =>
      val block = reader.getRowGroups.get(0)
      reader.getBloomFilterDataReader(block).readBloomFilter(block.getColumns.get(0)) shouldBe null
    }
  }

  test("dictionary reads discover payload sizes when the footer has no useful dictionary span") {
    val original = pruningBytes(dictionary = true, rows = 20000, distinct = 2000)
    val modified = rewriteFooter(original) { footer =>
      footer.getRow_groups.asScala.foreach(_.getColumns.asScala.foreach { column =>
        val meta = column.getMeta_data
        if (meta.isSetDictionary_page_offset) {
          meta.setData_page_offset(meta.getDictionary_page_offset)
        }
      })
    }
    val input = new MemoryFile(modified)
    val baseline = new MemoryFile(original)
    withResource(ParquetFileReader.open(GpuParquetIO.file(baseline.getDelegate))) { expected =>
      withResource(GpuParquetIO.openReader(input, new Path(input.path()),
          ParquetReadOptions.builder().build(), Map.empty)) { actual =>
        val column = actual.getFileMetaData.getSchema.getColumns.get(0)
        val left: DictionaryPageReadStore = actual.getDictionaryReader(0)
        val right: DictionaryPageReadStore = expected.getDictionaryReader(0)
        withResource(right) { _ =>
          left.readDictionaryPage(column).getBytes.toByteArray shouldBe
            right.readDictionaryPage(column).getBytes.toByteArray
        }
      }
    }
    input.vectorReads.size should be >= 2
    input.opens shouldBe 0
  }

  test("failed speculative ranges do not fail an unused column or poison dictionary caches") {
    val input = new MemoryFile(pruningBytes(dictionary = true))
    input.failOpen = true
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), Map.empty)) { base =>
      val reader = base.asInstanceOf[GpuParquetFileReader]
      val block = reader.getRowGroups.get(0)
      val schema = reader.getFileMetaData.getSchema
      reader.setFilterColumns(filterSchema, schema, Expressions.and(
        Expressions.equal("id", Int.box(2)), Expressions.equal("other", Int.box(22))), true)
      input.rejectedOffsets = Set(block.getColumns.get(1).getStartingPos)
      val dictionaries: DictionaryPageReadStore = reader.getDictionaryReader(block)
      val first = dictionaries.readDictionaryPage(schema.getColumns.get(0))
      first should not be null
      input.vectorReads.head.size shouldBe 2
      input.vectorReads(1).size shouldBe 1
      intercept[Exception] { dictionaries.readDictionaryPage(schema.getColumns.get(1)) }
      input.rejectedOffsets = Set.empty
      dictionaries.readDictionaryPage(schema.getColumns.get(1)) should not be null
      (dictionaries.readDictionaryPage(schema.getColumns.get(0)) eq first) shouldBe true
      reader.releaseRowGroup(block)
      intercept[IllegalArgumentException] {
        dictionaries.readDictionaryPage(schema.getColumns.get(0))
      }
    }
    input.opens shouldBe 0
  }

  test("dictionary cache owns its buffers until row-group release or reader close") {
    val allocated = new IdentityHashMap[ByteBuffer, java.lang.Boolean]()
    val allocator = new ByteBufferAllocator {
      override def isDirect: Boolean = true
      override def allocate(size: Int): ByteBuffer = {
        val buffer = ByteBuffer.allocateDirect(size)
        allocated.put(buffer, java.lang.Boolean.TRUE)
        buffer
      }
      override def release(buffer: ByteBuffer): Unit = {
        allocated.remove(buffer) shouldBe java.lang.Boolean.TRUE
      }
    }
    val input = new MemoryFile(pruningBytes(dictionary = true))
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().withAllocator(allocator).build(), Map.empty)) { base =>
      val reader = base.asInstanceOf[GpuParquetFileReader]
      allocated.size shouldBe 0 // Footer parsing released its temporary allocation.
      val block = reader.getRowGroups.get(0)
      val columns = reader.getFileMetaData.getSchema.getColumns
      val dictionaries: DictionaryPageReadStore = reader.getDictionaryReader(block)
      dictionaries.readDictionaryPage(columns.get(0)) should not be null
      allocated.size should be > 0
      reader.releaseRowGroup(block)
      allocated.size shouldBe 0
      val reloaded: DictionaryPageReadStore = reader.getDictionaryReader(block)
      reloaded.readDictionaryPage(columns.get(0)) should not be null
      allocated.size should be > 0
    }
    allocated.size shouldBe 0
  }

  test("bounded bloom read ahead is reused across row groups and retries failed reads") {
    val input = new MemoryFile(pruningBytes(dictionary = false, rows = 5000,
      distinct = 1000, bloomNDV = 1000, rowGroupBytes = 4096))
    input.failOpen = true
    withResource(GpuParquetIO.openReader(input, new Path(input.path()),
        ParquetReadOptions.builder().build(), Map.empty)) { base =>
      val reader = base.asInstanceOf[GpuParquetFileReader]
      val blocks = reader.getRowGroups.asScala
      blocks.size should be > 1
      val first = reader.getBloomFilterDataReader(blocks.head)
      input.failVectorRead = true
      first.readBloomFilter(blocks.head.getColumns.get(0)) shouldBe null
      input.failVectorRead = false
      val failedReads = input.vectorReads.size
      blocks.foreach { block =>
        val blooms = reader.getBloomFilterDataReader(block)
        val column = block.getColumns.get(0)
        val bloom = blooms.readBloomFilter(column)
        bloom should not be null
        val present = column.getStatistics.genericGetMin.asInstanceOf[Integer].intValue()
        bloom.findHash(bloom.hash(present)) shouldBe true
        reader.releaseRowGroup(block)
        intercept[IllegalArgumentException] { blooms.readBloomFilter(column) }
      }
      input.vectorReads.size - failedReads should be < blocks.size
      all(input.vectorReads.flatten.map(_.getLength)) should be <= 32L * 1024
    }
    input.opens shouldBe 0
  }
}
