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
import java.util.concurrent.ExecutionException

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuFileNotFoundException
import com.nvidia.spark.rapids.shims.GpuDataSourceRDD
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.SparkContext
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.read.{InputPartition, PartitionReader, PartitionReaderFactory}
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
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
