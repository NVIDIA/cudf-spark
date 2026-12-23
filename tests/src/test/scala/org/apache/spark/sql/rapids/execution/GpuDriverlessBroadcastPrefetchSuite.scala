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
package org.apache.spark.sql.rapids.execution

import java.io.FileNotFoundException
import java.util.concurrent.{ConcurrentLinkedQueue, ExecutionException, Future, TimeUnit}

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.io.async.AsyncRunner
import com.nvidia.spark.rapids.shims.{GpuDataSourceRDD, PartitionedFileUtilsShim}
import org.apache.hadoop.conf.Configuration
import org.mockito.Mockito.when
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.{SparkContext, TaskContext}
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode
import org.apache.spark.sql.connector.read.{InputPartition, PartitionReader, PartitionReaderFactory}
import org.apache.spark.sql.execution.datasources.{FileIndex, FilePartition, HadoopFsRelation, PartitionedFile}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ENSURE_REQUIREMENTS}
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.{LongType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuDriverlessBroadcastPrefetchSuite extends AnyFunSuite with MockitoSugar {
  private case class Input(rows: Int) extends InputPartition

  private class Readers extends PartitionReaderFactory {
    val opened = ArrayBuffer.empty[Int]
    val released = ArrayBuffer.empty[Int]
    var advances = 0

    override def createReader(partition: InputPartition): PartitionReader[InternalRow] =
      throw new UnsupportedOperationException

    override def createColumnarReader(partition: InputPartition): PartitionReader[ColumnarBatch] = {
      val rows = partition.asInstanceOf[Input].rows
      opened += rows
      new PartitionReader[ColumnarBatch] {
        private var pending = rows > 0
        override def next(): Boolean = {
          advances += 1
          val result = pending
          pending = false
          result
        }
        override def get(): ColumnarBatch = new ColumnarBatch(Array.empty, rows)
        override def close(): Unit = released += rows
      }
    }
  }

  private def withTask(body: MockTaskContext => Unit): Unit = {
    val context = new MockTaskContext(17299L, 0)
    TrampolineUtil.setTaskContext(context)
    try {
      body(context)
    } finally {
      try {
        context.markTaskComplete()
      } finally {
        TrampolineUtil.unsetTaskContext()
      }
    }
  }

  test("prefetch opens only the first reader and reuses it across empty inputs") {
    val readers = new Readers
    withTask { context =>
      val rdd = new GpuDataSourceRDD(mock[SparkContext],
        Seq(Seq(Input(1), Input(0), Input(3))), readers, includeRefreshHint = true,
        prefetch = Some(_ => true))
      val stream = rdd.compute(rdd.partitions.head, context).asInstanceOf[Iterator[ColumnarBatch]]
      assert(readers.opened.toList == List(1))
      assert(readers.advances == 0)
      val rows = stream.map(batch => withResource(batch)(_.numRows())).toList
      assert(rows == List(1, 3))
      assert(readers.opened.toList == List(1, 0, 3))
    }
    assert(readers.released.toList == List(1, 0, 3))
  }

  test("task completion releases an unconsumed reader if the build fails") {
    val readers = new Readers
    val error = intercept[IllegalStateException] {
      withTask { context =>
        val rdd = GpuDataSourceRDD(mock[SparkContext], Seq(Input(2)), readers,
          includeRefreshHint = true, prefetch = Some(_ => true))
        rdd.compute(rdd.partitions.head, context)
        assert(readers.released.isEmpty)
        throw new IllegalStateException("build failed")
      }
    }
    assert(error.getMessage == "build failed")
    assert(readers.advances == 0)
    assert(readers.released.toList == List(2))
  }

  private val missingPath = "file:///missing.parquet"

  private def withFailedPrefetch(onRelease: () => Unit)(body: Iterator[InternalRow] => Unit): Unit =
    withTask { context =>
      val files = Array(missingPath, "file:///ready.parquet").map { path =>
        PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, path, 0, 1)
      }
      val reader = new MultiFileCloudPartitionReaderBase(
          new Configuration(false), files, DefaultThreadPoolConf(2, false),
          2, Array.empty, Map.empty, 1000, 1L << 20) {
        override def getFileFormatShortName: String = "test"
        override def readBatches(meta: BufferInfo): Iterator[ColumnarBatch] =
          fail("unexpected decode")
        override def getBatchRunner(tc: TaskContext, file: PartitionedFile,
            conf: Configuration, filters: Array[Filter]): AsyncRunner[BufferInfo] =
          AsyncRunner.newUnboundedTask(() => {
            if (file == files.head) throw new FileNotFoundException(missingPath)
            val result = new HostMemoryBuffersWithMetaDataBase {
              override def partitionedFile: PartitionedFile = file
              override def memBuffersAndSizes: Array[SingleHMBAndMeta] = Array.empty
              override def bytesRead: Long = 0
            }
            result.addReleaseResourceCallback(onRelease)
            result
          })
      }
      val factory = new Readers {
        override def createColumnarReader(p: InputPartition): PartitionReader[ColumnarBatch] = {
          reader.eagerPrefetchInit()
          reader
        }
      }
      val rdd = GpuDataSourceRDD(mock[SparkContext], Seq(Input(2)), factory,
        includeRefreshHint = true, prefetch = Some(_ => true))
      val stream = rdd.compute(rdd.partitions.head, context)
      // Wait for publication without consuming either result or racing cancel(false).
      val field = classOf[MultiFileCloudPartitionReaderBase].getDeclaredField("tasks")
      field.setAccessible(true)
      val tasks = field.get(reader).asInstanceOf[ConcurrentLinkedQueue[Future[_]]].iterator()
      val error = intercept[ExecutionException](tasks.next().get(10, TimeUnit.SECONDS))
      assert(error.getCause.isInstanceOf[FileNotFoundException])
      tasks.next().get(10, TimeUnit.SECONDS)
      body(stream)
    }

  test("unconsumed prefetch discards a read failure but releases the completed sibling") {
    var released = 0
    withFailedPrefetch(() => released += 1)(_ => ())
    assert(released == 1)
  }

  test("a failed prefetch does not replace the build failure at task completion") {
    val build = new IllegalStateException("build failed")
    var released = 0
    val error = intercept[IllegalStateException] {
      withFailedPrefetch(() => released += 1)(_ => throw build)
    }
    assert(error eq build)
    assert(released == 1)
  }

  test("unconsumed prefetch does not hide a cleanup failure") {
    val cleanup = new ExecutionException(new IllegalStateException("release failed"))
    val error = intercept[ExecutionException] {
      withFailedPrefetch(() => throw cleanup)(_ => ())
    }
    assert(error eq cleanup)
  }

  test("consuming a failed prefetch preserves Spark missing-file diagnostics") {
    var released = 0
    withFailedPrefetch(() => released += 1) { stream =>
      val error = intercept[Exception](stream.hasNext)
      assert(!error.isInstanceOf[ExecutionException])
      assert(error.getMessage.contains("missing.parquet"))
    }
    assert(released == 1)
  }

  test("prefetch stops at a stream shuffle and excludes coalescing readers") {
    assume(!ShimLoader.getShimVersion.isInstanceOf[DatabricksShimVersion],
      "Databricks plans no driverless broadcast")
    val session = SparkSession.builder().master("local[1]").appName(getClass.getSimpleName)
      .config("spark.ui.enabled", "false")
      .config("spark.sql.adaptive.enabled", "false")
      .config("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .config(RapidsConf.SHUFFLE_MANAGER_MODE.key, "UCX")
      .config(RowBasedShuffleChecksumConf.ChecksumEnabledKey, "false")
      .config(RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey, "false")
      .getOrCreate()
    withResource(session) { spark =>
      val key = AttributeReference("key", LongType)()
      val schema = new StructType().add("key", LongType)
      val index = mock[FileIndex]
      when(index.rootPaths).thenReturn(Seq.empty)
      val relation = HadoopFsRelation(index, new StructType(), schema, None,
        new GpuReadParquetFileFormat, Map.empty)(spark)
      val file = PartitionedFileUtilsShim.newPartitionedFile(
        InternalRow.empty, "file:///probe.parquet", 0, 1)
      val build = GpuRangeExec(0, 2, 1, 1, Seq(key.newInstance()), 1024)
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, build)
      for (reader <- Seq("MULTITHREADED", "COALESCING"); shuffle <- Seq(false, true)) {
        val conf = new RapidsConf(Map(
          RapidsConf.DRIVERLESS_BROADCAST_ENABLED.key -> "true",
          RapidsConf.SHUFFLE_MANAGER_MODE.key -> "UCX",
          RapidsConf.HASH_TABLE_REUSE.key -> "false",
          RapidsConf.PARQUET_READER_TYPE.key -> reader,
          RapidsConf.MULTITHREAD_READ_MEMORY_LIMIT_ENABLED.key -> "false"))
        val scan = GpuFileSourceScanExec(relation, Seq(key), schema, Nil, None, None,
          Nil, None)(conf)
        val stream = if (shuffle) {
          GpuShuffleExchangeExec(GpuSinglePartitioning, scan,
            ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
        } else scan
        val join = DriverlessBroadcastTestShim.join(stream,
          GpuBroadcastExchangeExec(IdentityBroadcastMode, build)(cpu))
        val rewritten = GpuDriverlessBroadcastHashJoinExec.rewrite(join, conf)
        assert(rewritten.isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
        // The plan marks the scan. The factory decides per partition whether it can open early.
        assert(scan.metadata("Eager_IO_Prefetch") == (!shuffle).toString)
        val factory = scan.readerFactory.asInstanceOf[MultiFilePartitionReaderFactoryBase]
        assert(factory.canPrefetch(FilePartition(0, Array(file))) == (reader == "MULTITHREADED"))
      }
    }
  }

  test("ineligible and unmarked inputs stay lazy") {
    withTask { context =>
      val readers = new Readers
      Seq(None, Some((_: InputPartition) => false)).foreach { prefetch =>
        val rdd = GpuDataSourceRDD(mock[SparkContext], Seq(Input(2)), readers,
          includeRefreshHint = true, prefetch = prefetch)
        rdd.compute(rdd.partitions.head, context)
      }
      assert(readers.opened.isEmpty)
    }
  }

  test("prefetch preserves Spark missing-file diagnostics during reader construction") {
    val path = "file:/missing%20probe.parquet"
    val readers = new Readers {
      override def createColumnarReader(p: InputPartition): PartitionReader[ColumnarBatch] =
        throw new ExecutionException(
          GpuFileNotFoundException(path, new FileNotFoundException(path)))
    }
    withTask { context =>
      val rdd = GpuDataSourceRDD(mock[SparkContext], Seq(Input(2)), readers,
        includeRefreshHint = true, prefetch = Some(_ => true))
      val error = intercept[Exception](rdd.compute(rdd.partitions.head, context))
      assert(!error.isInstanceOf[ExecutionException])
      assert(error.getMessage.contains(path))
    }
  }
}
