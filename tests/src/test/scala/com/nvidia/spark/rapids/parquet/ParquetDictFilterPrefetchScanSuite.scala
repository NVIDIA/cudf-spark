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

import java.io.File
import java.nio.file.Files
import java.util.OptionalLong

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.RapidsConf.ParquetFooterReaderType
import com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO
import com.nvidia.spark.rapids.jni.fileio.{RapidsFileIO, RapidsInputFile, SeekableInputStream}
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.HadoopReadOptions
import org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.example.{ExampleParquetWriter, GroupWriteSupport}
import org.apache.parquet.hadoop.util.HadoopInputFile
import org.apache.parquet.schema.MessageTypeParser
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.sources.{EqualTo, Filter}
import org.apache.spark.sql.types.{IntegerType, StringType, StructType}

/**
 * Row group filtering of a scan with dictionary filter prefetch enabled, covering the wiring in
 * GpuParquetFileFilterHandler that ParquetDictFilterPrefetchSuite does not reach: the footer
 * capture of both footer readers, the split range and the vectored read through the file IO.
 */
class ParquetDictFilterPrefetchScanSuite extends AnyFunSuite with BeforeAndAfterAll {
  private val schema = MessageTypeParser.parseMessageType(
    "message test { required binary s (UTF8); required int32 i; }")
  private val readSchema = new StructType().add("s", StringType).add("i", IntegerType)
  private val dir = Files.createTempDirectory("dict-filter-prefetch-scan").toFile
  private val file = new File(dir, "test.parquet")
  private val path = new Path(file.toURI)
  // b3 lies inside the statistics of every row group, so each row group needs its dictionary
  private val filters = Array[Filter](EqualTo("s", "b3"))

  // withRowGroupSize(Int) is deprecated in newer parquet-mr but the only option in older ones
  @scala.annotation.nowarn("msg=deprecated")
  override def beforeAll(): Unit = {
    val conf = new Configuration(false)
    GroupWriteSupport.setSchema(schema, conf)
    val writer = ExampleParquetWriter.builder(path).withConf(conf)
      .withRowGroupSize(8 * 1024).withPageSize(1024).withDictionaryPageSize(64 * 1024)
      .withDictionaryEncoding(true).build()
    val groups = new SimpleGroupFactory(schema)
    try {
      // every 400 rows have s in {"a", "c"} plus one value of their own
      (0 until 4000).foreach { r =>
        val s = r % 3 match {
          case 0 => "a"
          case 1 => "c"
          case _ => s"b${r / 400}"
        }
        writer.write(groups.newGroup().append("s", s).append("i", r))
      }
    } finally {
      writer.close()
    }
  }

  override def afterAll(): Unit = {
    file.delete()
    new File(dir, ".test.parquet.crc").delete()
    dir.delete()
  }

  /** Hadoop file IO that records the number of ranges of each vectored read. */
  private class RecordingFileIO extends RapidsFileIO {
    private val delegate = new HadoopFileIO(new Configuration(false))
    val vectoredReads = new ArrayBuffer[Int]

    override def newInputFile(path: String): RapidsInputFile = {
      val in = delegate.newInputFile(path)
      new RapidsInputFile {
        override def path(): String = in.path()

        override def getLength(): Long = in.getLength

        override def getLastModificationTime(): OptionalLong = in.getLastModificationTime

        override def readVectored(
            output: HostMemoryBuffer,
            copyRanges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
          vectoredReads += copyRanges.size
          in.readVectored(output, copyRanges)
        }

        override def readTail(length: Long, output: HostMemoryBuffer): Unit =
          in.readTail(length, output)

        override def open(): SeekableInputStream = in.open()
      }
    }
  }

  private def rowGroupCount(start: Long, length: Long): Int = {
    val conf = new Configuration(false)
    val options = HadoopReadOptions.builder(conf).withRange(start, start + length).build()
    withResource(ParquetFileReader.open(HadoopInputFile.fromPath(path, conf), options)) {
      _.getRowGroups.size
    }
  }

  /** Starting positions of the row groups a scan of the split keeps. */
  private def filterBlocks(
      fileIO: RapidsFileIO,
      footerType: ParquetFooterReaderType.Value,
      prefetch: Boolean,
      start: Long,
      length: Long): Seq[Long] = {
    val sqlConf = new SQLConf()
    sqlConf.setConfString(RapidsConf.PARQUET_DICTIONARY_FILTER_PREFETCH.key, prefetch.toString)
    val split = PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty,
      file.toURI.toString, start, length)
    GpuParquetFileFilterHandler(sqlConf, Map.empty).filterBlocks(fileIO, footerType, split,
      new Configuration(false), filters, readSchema).blocks.map(_.getStartingPos).toList
  }

  /** Runs `body` and returns the prefetch (successes, failures) it added. */
  private def prefetchCounts(body: => Unit): (Long, Long) = {
    val successes = ParquetDictFilterPrefetch.successCount
    val failures = ParquetDictFilterPrefetch.failureCount
    body
    (ParquetDictFilterPrefetch.successCount - successes,
      ParquetDictFilterPrefetch.failureCount - failures)
  }

  for (footerType <- Seq(ParquetFooterReaderType.NATIVE, ParquetFooterReaderType.JAVA);
       split <- Seq("whole file", "first half", "second half")) {
    test(s"a scan prefetches dictionaries with one vectored read: $footerType footer, $split") {
      // beforeAll writes the file after the tests are registered, so its length is read here
      val fileLength = file.length
      val (start, length) = split match {
        case "whole file" => (0L, fileLength)
        case "first half" => (0L, fileLength / 2)
        case _ => (fileLength / 2, fileLength - fileLength / 2)
      }
      val inSplit = rowGroupCount(start, length)
      assert(inSplit > 0, "the split needs row groups")

      val pathBasedIO = new RecordingFileIO
      var expected: Seq[Long] = null
      assertResult((0L, 0L), "the prefetch path is not used when it is disabled") {
        prefetchCounts {
          expected = filterBlocks(pathBasedIO, footerType, prefetch = false, start, length)
        }
      }
      if (split == "whole file") {
        assert(expected.nonEmpty && expected.size < inSplit,
          s"dictionary filtering keeps ${expected.size} of $inSplit row groups")
      }

      val prefetchIO = new RecordingFileIO
      var kept: Seq[Long] = null
      assertResult((1L, 0L), "prefetch ran once without falling back to parquet-mr") {
        prefetchCounts {
          kept = filterBlocks(prefetchIO, footerType, prefetch = true, start, length)
        }
      }
      assertResult(expected)(kept)
      // after the reads both paths make for the footer, one more vectored read fetches the
      // dictionary of s of every row group in the split
      assertResult(pathBasedIO.vectoredReads.toList :+ inSplit)(prefetchIO.vectoredReads.toList)
    }
  }
}
