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

import java.io.{ByteArrayOutputStream, IOException}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Paths}
import java.util.UUID

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream
import org.apache.hadoop.fs.{FileUtil, Path}
import org.apache.iceberg.io.{InputFile, SeekableInputStream => IcebergSeekableInputStream}
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore
import org.apache.iceberg.shaded.org.apache.parquet.compression.CompressionCodecFactory
import org.apache.iceberg.shaded.org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.iceberg.shaded.org.apache.parquet.io.{InputFile => ParquetInputFile, ParquetDecodingException}
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageTypeParser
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
      withResource(ParquetFileReader.open(
          GpuParquetIO.file(org.apache.iceberg.Files.localInput(fixture.toFile)))) { expected =>
        withResource(GpuParquetIO.openReader(input, new Path(input.path()),
            ParquetReadOptions.builder().build(), Map.empty)) { actual =>
          parentFile.get(actual).asInstanceOf[ParquetInputFile].getLength shouldBe input.getLength
          actual.getFileMetaData.getSchema shouldBe expected.getFileMetaData.getSchema
          actual.getRowGroups.asScala.map(_.getStartingPos) shouldBe
            expected.getRowGroups.asScala.map(_.getStartingPos)
          actual.getRecordCount shouldBe expected.getRecordCount
        }
      }
      input.tailReads shouldBe tailReads
      input.bodyReads shouldBe 0
      input.opens shouldBe 1
      input.closes shouldBe 1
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

  test("reader initialization releases footer buffers and codecs if opening the source fails") {
    val input = new MemoryFile(parquetBytes)
    input.failOpen = true
    val codecs = mock(classOf[CompressionCodecFactory])
    val options = ParquetReadOptions.builder().withCodecFactory(codecs).build()
    intercept[IOException] {
      GpuParquetIO.openReader(input, new Path(input.path()), options, Map.empty)
    }.getMessage shouldBe "stream open failed"
    verify(codecs).release()
    awaitCachedFooter(input)
    eventually(timeout(Span(10, Seconds))) {
      all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
    }
    input.bodyReads shouldBe 0
    input.opens shouldBe 1
    input.closes shouldBe 0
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
              withResource(dictionaries) { _ =>
                withResource(expectedDictionaries) { _ =>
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
            }
            dictionaryCount should be > 0
            input.vectorReads shouldBe empty
            input.bodyReads should be > 0
            input.opens shouldBe 1
          }
      }
      input.closes shouldBe input.opens
    }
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

  private val parentFile = {
    val field = classOf[ParquetFileReader].getDeclaredField("file")
    field.setAccessible(true)
    field
  }

  test("getFooter repopulates the parent cache through FileCache") {
    val input = new MemoryFile(parquetBytes)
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
      (0 until 5).foreach { _ => (reader.getFooter eq reloaded) shouldBe true }
      hits.value shouldBe 1L
      misses.value shouldBe 1L
      input.tailReads shouldBe tailReads
      input.vectorReads shouldBe empty
      input.opens shouldBe 1
      input.bodyReads shouldBe 0
    }
    input.closes shouldBe 1
  }

  test("failed getFooter tail reads leave the parent cache empty and can be retried") {
    val fixture = Paths.get(getClass.getResource("/disorder-read-schema.parquet").toURI)
    val input = new MemoryFile(Files.readAllBytes(fixture))
    input.failBodyRead = true
    input.failVectorRead = true
    // Reserve the entry so these reads exercise misses without asynchronous cache population.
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
        input.tailReads shouldBe 3
        (reader.getFooter eq reloaded) shouldBe true
        input.tailReads shouldBe 3
        all(input.tailBuffers.map(_.getRefCount)) shouldBe 0
        input.vectorReads shouldBe empty
        input.opens shouldBe 1
        input.bodyReads shouldBe 0
      }
      input.closes shouldBe 1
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
    input.opens shouldBe 2
    input.closes shouldBe 2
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
    input.opens shouldBe 1
    input.closes shouldBe 1
  }

  test("footer buffers are released before reader close and getters need no source reads") {
    val fixture = Paths.get(getClass.getResource("/disorder-read-schema.parquet").toURI)
    val input = new MemoryFile(Files.readAllBytes(fixture))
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
      input.opens shouldBe 2
      input.bodyReads shouldBe 0
    }
    input.closes shouldBe 2
  }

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

  test("cached footer leaves native bloom reads usable and closes their stream") {
    val data = pruningBytes(dictionary = false)
    val input = new MemoryFile(data)
    val baseline = new MemoryFile(data)
    withResource(ParquetFileReader.open(GpuParquetIO.file(baseline.getDelegate))) { expected =>
      withResource(GpuParquetIO.openReader(input, new Path(input.path()),
          ParquetReadOptions.builder().build(), Map.empty)) { actual =>
        input.opens shouldBe 1
        input.bodyReads shouldBe 0
        val block = actual.getRowGroups.get(0)
        val nativeBlock = expected.getRowGroups.get(0)
        val bloom = actual.getBloomFilterDataReader(block).readBloomFilter(block.getColumns.get(0))
        val nativeBloom = expected.getBloomFilterDataReader(nativeBlock)
          .readBloomFilter(nativeBlock.getColumns.get(0))
        bloom should not be null
        val bytes = new ByteArrayOutputStream
        val nativeBytes = new ByteArrayOutputStream
        bloom.writeTo(bytes)
        nativeBloom.writeTo(nativeBytes)
        bytes.toByteArray shouldBe nativeBytes.toByteArray
        input.opens shouldBe 1
        input.vectorReads shouldBe empty
      }
    }
    input.closes shouldBe 1
  }
}
