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

import java.io.File
import java.nio.ByteBuffer
import java.nio.channels.SeekableByteChannel
import java.nio.file.Files
import java.util.{Collections, List => JList, Map => JMap, OptionalLong}

import scala.collection.mutable

import ai.rapids.cudf.HostMemoryBuffer
import com.codahale.metrics.MetricRegistry
import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric, NoopMetric, SparkQueryCompareTestSuite}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.filecache.{FileCache, FileCacheConf, FileCacheManager}
import com.nvidia.spark.rapids.fileio.CachedColumnarInputFile
import com.nvidia.spark.rapids.fileio.hadoop.HadoopInputFile
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.example.data.simple.SimpleGroup
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.iceberg.shaded.org.apache.parquet.schema.{MessageType, PrimitiveType}
import org.apache.iceberg.shaded.org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName
import org.apache.iceberg.shaded.org.apache.parquet.schema.Type.Repetition

import org.apache.spark.SparkConf
import org.apache.spark.api.plugin.PluginContext
import org.apache.spark.resource.ResourceInformation
import org.apache.spark.sql.rapids.filecache.FileCacheLocalDirsManager

class GpuParquetFileReaderCacheSuite extends SparkQueryCompareTestSuite {

  private class ByteArrayChannel(data: Array[Byte]) extends SeekableByteChannel {
    private var pos = 0
    private var open = true

    override def read(dst: ByteBuffer): Int = {
      if (pos >= data.length) {
        return -1
      }
      val n = math.min(dst.remaining(), data.length - pos)
      dst.put(data, pos, n)
      pos += n
      n
    }

    override def write(src: ByteBuffer): Int = throw new UnsupportedOperationException
    override def position(): Long = pos.toLong
    override def position(newPosition: Long): SeekableByteChannel = {
      pos = Math.toIntExact(newPosition)
      this
    }
    override def size(): Long = data.length.toLong
    override def truncate(size: Long): SeekableByteChannel = throw new UnsupportedOperationException
    override def isOpen: Boolean = open
    override def close(): Unit = { open = false }
  }

  private class InMemoryFileCache extends FileCache {
    private val footers = mutable.HashMap.empty[String, Array[Byte]]
    private val ranges = mutable.HashMap.empty[(String, Long, Long), Array[Byte]]

    override def getFooter(file: RapidsInputFile): Option[HostMemoryBuffer] = {
      footers.get(file.path()).map { bytes =>
        val buf = HostMemoryBuffer.allocate(bytes.length, false)
        buf.setBytes(0L, bytes, 0, bytes.length)
        buf
      }
    }

    override def startFooterCache(file: RapidsInputFile): Option[FileCacheStartedToken] = {
      Some(new FileCacheStartedToken {
        override def complete(buff: HostMemoryBuffer): Unit = {
          withResource(buff) { b =>
            val bytes = new Array[Byte](Math.toIntExact(b.getLength))
            b.getBytes(bytes, 0, 0L, bytes.length)
            footers.put(file.path(), bytes)
          }
        }
        override def cancel(): Unit = {}
      })
    }

    override def getDataRangeChannel(
        file: RapidsInputFile,
        offset: Long,
        length: Long): Option[SeekableByteChannel] = {
      ranges.get((file.path(), offset, length)).map(new ByteArrayChannel(_))
    }

    override def startDataRangeCache(
        file: RapidsInputFile,
        offset: Long,
        length: Long): Option[FileCacheStartedToken] = {
      Some(new FileCacheStartedToken {
        override def complete(buff: HostMemoryBuffer): Unit = {
          withResource(buff) { b =>
            val bytes = new Array[Byte](Math.toIntExact(b.getLength))
            b.getBytes(bytes, 0, 0L, bytes.length)
            ranges.put((file.path(), offset, length), bytes)
          }
        }
        override def cancel(): Unit = {}
      })
    }

    override def close(): Unit = {}
  }

  private class StubPluginContext(sparkConf: SparkConf) extends PluginContext {
    private val registry = new MetricRegistry
    override def metricRegistry(): MetricRegistry = registry
    override def conf(): SparkConf = sparkConf
    override def executorID(): String = "0"
    override def hostname(): String = "localhost"
    override def resources(): JMap[String, ResourceInformation] = Collections.emptyMap()
    override def send(message: AnyRef): Unit = {}
    override def ask(message: AnyRef): AnyRef = null
  }

  private class CountingInputFile(delegate: RapidsInputFile) extends RapidsInputFile {
    var tailReads = 0
    var vectoredReads = 0
    var openCalls = 0

    override def path(): String = delegate.path()
    override def getLength: Long = delegate.getLength
    override def getLastModificationTime: OptionalLong = delegate.getLastModificationTime

    override def open(): SeekableInputStream = {
      openCalls += 1
      delegate.open()
    }

    override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
      tailReads += 1
      delegate.readTail(length, output)
    }

    override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Unit = {
      vectoredReads += 1
      delegate.readVectored(output, ranges)
    }
  }

  private def newCacheMetrics(): Map[String, GpuMetric] = Map(
    GpuMetric.FILECACHE_FOOTER_HITS -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_HITS_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_MISSES -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_MISSES_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_FOOTER_READ_TIME -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_HITS -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_HITS_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_MISSES -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_MISSES_SIZE -> new LocalGpuMetric,
    GpuMetric.FILECACHE_DATA_RANGE_READ_TIME -> new LocalGpuMetric
  )

  private def writeParquetWithDictAndBloom(dir: File): Path = {
    val file = new File(dir, "part-0.parquet")
    val path = new Path(file.toURI)
    val schema = new MessageType(
      "test",
      new PrimitiveType(Repetition.OPTIONAL, PrimitiveTypeName.INT32, "c0"),
      new PrimitiveType(Repetition.OPTIONAL, PrimitiveTypeName.INT32, "c1"))
    // Parquet skips writing bloom filters for pure-dictionary columns, so use c0 for dictionary
    // and c1 (plain-encoded) for bloom filter.
    val writer = ExampleParquetWriter.builder(path)
      .withConf(new Configuration())
      .withType(schema)
      .withDictionaryEncoding("c0", true)
      .withDictionaryEncoding("c1", false)
      .withBloomFilterEnabled("c1", true)
      .withBloomFilterNDV("c1", 100L)
      .build()
    try {
      (0 until 200).foreach { i =>
        val group = new SimpleGroup(schema)
        group.add("c0", i % 4)
        group.add("c1", i)
        writer.write(group)
      }
    } finally {
      writer.close()
    }
    path
  }

  private def deleteRecursively(file: File): Unit = {
    if (file.isDirectory) {
      Option(file.listFiles()).foreach(_.foreach(deleteRecursively))
    }
    file.delete()
  }

  private def readAllMetadata(reader: GpuParquetFileReader): (Int, Boolean, Boolean) = {
    val footer = reader.getFooter
    val schema = footer.getFileMetaData.getSchema
    val block = footer.getBlocks.get(0)
    val dictColDesc = schema.getColumns.get(0)
    val bloomColMeta = block.getColumns.get(1)

    val dictSize = withResource(
      reader.getDictionaryReaders(NoopMetric, 4096, 8 << 20, 16 << 20).apply(block)) { store =>
      val dictPage = store.readDictionaryPage(dictColDesc)
      assert(dictPage != null)
      dictPage.getDictionarySize
    }
    val bloom = reader.getBloomFilterReaders().apply(block).readBloomFilter(bloomColMeta)
    assert(bloom != null)
    (dictSize, bloom.findHash(bloom.hash(42)), bloom.findHash(bloom.hash(999)))
  }

  test("GpuParquetFileReader caches footer, dictionary, and bloom with zero remote reads on hit") {
    val dir = Files.createTempDirectory("gpu-parquet-reader-cache-ut").toFile
    try {
      val path = writeParquetWithDictAndBloom(dir)
      withGpuSparkSession { spark =>
        val counting = new CountingInputFile(
          HadoopInputFile.create(path, spark.sparkContext.hadoopConfiguration))
        val cache = new InMemoryFileCache

        val options = ParquetReadOptions.builder().build()
        val metrics1 = newCacheMetrics()
        val first = withResource(new GpuParquetFileReader(
            CachedColumnarInputFile.wrap(
              new IcebergParquetColumnarInputFile(counting, path, options, metrics1),
              cache, metrics1),
            options)) { reader =>
          readAllMetadata(reader)
        }
        assert(first == ((4, true, false)))
        assert(counting.tailReads > 0)
        assert(counting.vectoredReads >= 2)
        assert(metrics1(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
        assert(metrics1(GpuMetric.FILECACHE_FOOTER_HITS).value == 0L)
        assert(metrics1(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value >= 2L)
        assert(metrics1(GpuMetric.FILECACHE_DATA_RANGE_HITS).value == 0L)

        val tailAfterPass1 = counting.tailReads
        val vectoredAfterPass1 = counting.vectoredReads
        val opensAfterPass1 = counting.openCalls

        val metrics2 = newCacheMetrics()
        val second = withResource(new GpuParquetFileReader(
            CachedColumnarInputFile.wrap(
              new IcebergParquetColumnarInputFile(counting, path, options, metrics2),
              cache, metrics2),
            options)) { reader =>
          readAllMetadata(reader)
        }
        assert(second == first)
        assert(counting.tailReads == tailAfterPass1)
        assert(counting.vectoredReads == vectoredAfterPass1)
        assert(counting.openCalls == opensAfterPass1)
        assert(metrics2(GpuMetric.FILECACHE_FOOTER_HITS).value == 1L)
        assert(metrics2(GpuMetric.FILECACHE_FOOTER_MISSES).value == 0L)
        assert(metrics2(GpuMetric.FILECACHE_DATA_RANGE_HITS).value >= 2L)
        assert(metrics2(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value == 0L)
      }
    } finally {
      deleteRecursively(dir)
    }
  }

  test("GpuParquetFileReader hits real FileCacheManager for footer, dictionary, and bloom") {
    val dir = Files.createTempDirectory("gpu-parquet-reader-real-fc").toFile
    val cacheDir = Files.createTempDirectory("gpu-parquet-reader-fc-store").toFile
    try {
      val path = writeParquetWithDictAndBloom(dir)
      withGpuSparkSession { spark =>
        val sparkConf = new SparkConf(false)
          .set("spark.local.dir", cacheDir.getAbsolutePath)
        val fcConf = new FileCacheConf(Map(
          "spark.rapids.filecache.enabled" -> "true",
          "spark.rapids.filecache.maxSize" -> "64m"))
        val dirsMgr = new FileCacheLocalDirsManager(cacheDir.getAbsolutePath, sparkConf)
        withResource(new FileCacheManager(new StubPluginContext(sparkConf), fcConf, dirsMgr)) {
          realCache =>
            val counting = new CountingInputFile(
              HadoopInputFile.create(path, spark.sparkContext.hadoopConfiguration))

            // Pass 1 misses and populates the real RocksDB-backed FileCacheManager.
            val options = ParquetReadOptions.builder().build()
            val metrics1 = newCacheMetrics()
            val first = withResource(new GpuParquetFileReader(
                CachedColumnarInputFile.wrap(
                  new IcebergParquetColumnarInputFile(counting, path, options, metrics1),
                  realCache, metrics1),
                options)) { reader =>
              readAllMetadata(reader)
            }
            assert(first == ((4, true, false)))
            assert(metrics1(GpuMetric.FILECACHE_FOOTER_MISSES).value == 1L)
            assert(metrics1(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value >= 2L)

            // FileCacheManager writes asynchronously; wait briefly until all entries hit.
            var attempts = 0
            var metrics2 = newCacheMetrics()
            var hitPassDeltaReads = -1
            while (attempts < 25 &&
                (metrics2(GpuMetric.FILECACHE_FOOTER_HITS).value == 0L ||
                  metrics2(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value > 0L)) {
              if (attempts > 0) {
                Thread.sleep(100)
              }
              val beforeTail = counting.tailReads
              val beforeVec = counting.vectoredReads
              metrics2 = newCacheMetrics()
              val second = withResource(new GpuParquetFileReader(
                  CachedColumnarInputFile.wrap(
                    new IcebergParquetColumnarInputFile(counting, path, options, metrics2),
                    realCache, metrics2),
                  options)) { reader =>
                readAllMetadata(reader)
              }
              assert(second == first)
              hitPassDeltaReads = (counting.tailReads - beforeTail) +
                (counting.vectoredReads - beforeVec)
              attempts += 1
            }
            assert(metrics2(GpuMetric.FILECACHE_FOOTER_HITS).value == 1L)
            assert(metrics2(GpuMetric.FILECACHE_FOOTER_MISSES).value == 0L)
            assert(metrics2(GpuMetric.FILECACHE_DATA_RANGE_HITS).value >= 2L)
            assert(metrics2(GpuMetric.FILECACHE_DATA_RANGE_MISSES).value == 0L)
            assert(hitPassDeltaReads == 0)
        }
      }
    } finally {
      deleteRecursively(dir)
      deleteRecursively(cacheDir)
    }
  }
}
