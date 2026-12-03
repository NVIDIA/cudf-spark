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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Paths}
import java.util.UUID
import java.util.function.IntPredicate

import scala.collection.JavaConverters._
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream
import org.apache.hadoop.fs.{FileUtil, Path}
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.Expression
import org.apache.iceberg.io.{InputFile, SeekableInputStream => IcebergSeekableInputStream}
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.bytes.BytesInput
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore
import org.apache.iceberg.shaded.org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.iceberg.shaded.org.apache.parquet.format.{FileMetaData => FormatFileMetaData, Util}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.{BlockMetaData, CompressionCodecName}
import org.apache.iceberg.shaded.org.apache.parquet.schema.{MessageType, MessageTypeParser}
import org.apache.iceberg.types.Types
import org.mockito.Mockito.mock
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers

import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.shims.TrampolineConnectShims.getBuilder

abstract class ParquetMetadataReadSuiteBase
    extends AnyFunSuite with Matchers with BeforeAndAfterAll {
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

  protected def withReaders[T](input: MemoryFile, data: Array[Byte],
      options: ParquetReadOptions)(f: (ParquetFileReader, GpuParquetFileReader) => T): T = {
    withResource(ParquetFileReader.open(GpuParquetIO.file(new MemoryFile(data).getDelegate))) {
      nativeReader =>
        withResource(new GpuParquetFileReader(input, options, Map.empty)) { gpuReader =>
          f(nativeReader, gpuReader)
        }
    }
  }

  protected def nativeRowGroupFilter(reader: ParquetFileReader, requiredSchema: Schema,
      fileSchema: MessageType, filter: Expression, caseSensitive: Boolean,
      metric: GpuMetric): IntPredicate = {
    ParquetReadUtils.rowGroupFilter(reader.getRowGroups, requiredSchema, fileSchema,
      filter, caseSensitive, metric, (block, dictionary) => {
        withNativeDictionary(reader, block) { store =>
          dictionary.shouldRead(fileSchema, block, store)
        }
      }, block => reader.getBloomFilterDataReader(block))
  }

  protected def withNativeDictionary[T](reader: ParquetFileReader, block: BlockMetaData)(
      f: DictionaryPageReadStore => T): T = {
    val store: DictionaryPageReadStore = reader.getDictionaryReader(block)
    try {
      f(store)
    } finally {
      // The 1.6 store has no close contract; newer stores own allocator buffers.
      store match {
        case closeable: AutoCloseable => closeable.close()
        case _ =>
      }
    }
  }

  protected def readBytes(input: BytesInput): Array[Byte] = {
    val out = new ByteArrayOutputStream(Math.toIntExact(input.size()))
    input.writeAllTo(out)
    out.toByteArray
  }

  protected def parquetBytes: Array[Byte] =
    Files.readAllBytes(Paths.get(getClass.getResource("/file-splits.parquet").toURI))

  protected class MemoryFile(data: Array[Byte]) extends IcebergInputFile(mock(classOf[InputFile])) {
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

  protected val filterSchema = new Schema(
    Types.NestedField.required(1, "id", Types.IntegerType.get()),
    Types.NestedField.required(2, "other", Types.IntegerType.get()),
    Types.NestedField.required(3, "bloom_only", Types.IntegerType.get()))

  protected def pruningBytes(dictionary: Boolean, rows: Int = 100,
      distinct: Int = 5, bloomNDV: Long = 10,
      rowGroupBytes: Long = 128 * 1024 * 1024,
      codec: CompressionCodecName = CompressionCodecName.SNAPPY): Array[Byte] = {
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
          .withCompressionCodec(codec)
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

  protected def rewriteFooter(data: Array[Byte])(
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

}
