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
package org.apache.spark.sql.rapids

import com.nvidia.spark.rapids.ColumnarOutputWriterFactory
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.mapreduce.TaskAttemptContext
import org.mockito.ArgumentCaptor
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{verify, when}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.internal.io.FileCommitProtocol
import org.apache.spark.internal.io.FileCommitProtocol.TaskCommitMessage
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.util.SerializableConfiguration

class GpuFileFormatWriterConfIsolationSuite extends AnyFunSuite {

  test("executeTask clones description.serializableHadoopConf before setting task properties") {
    val sharedConf = new Configuration(false)
    sharedConf.set("rapids.test.key", "original")

    val col = AttributeReference("a", IntegerType)()
    val description = new GpuWriteJobDescription(
      uuid = "test-job-uuid",
      serializableHadoopConf = new SerializableConfiguration(sharedConf),
      outputWriterFactory = mock[ColumnarOutputWriterFactory],
      allColumns = Seq(col),
      dataColumns = Seq(col),
      partitionColumns = Seq.empty,
      bucketSpec = None,
      path = "/tmp/unused",
      customPartitionLocations = Map.empty,
      maxRecordsPerFile = 0L,
      timeZoneId = "UTC",
      statsTrackers = Seq.empty,
      concurrentWriterPartitionFlushSize = 0L)

    val committer = mock[FileCommitProtocol]
    when(committer.commitTask(any[TaskAttemptContext]())).thenReturn(new TaskCommitMessage(None))

    GpuFileFormatWriter.executeTask(
      description,
      "20260101000000",
      0,
      1,
      0,
      committer,
      Iterator.empty,
      None,
      None,
      Seq.empty)

    val ctxCaptor = ArgumentCaptor.forClass(classOf[TaskAttemptContext])
    verify(committer).setupTask(ctxCaptor.capture())
    val taskConf = ctxCaptor.getValue.getConfiguration

    assert(taskConf ne sharedConf)
    assert(taskConf.get("rapids.test.key") == "original")
    assert(taskConf.get("mapreduce.job.id") != null)
    assert(taskConf.get("mapreduce.task.id") != null)
    assert(taskConf.get("mapreduce.task.attempt.id") != null)
    assert(taskConf.getBoolean("mapreduce.task.ismap", false))
    assert(taskConf.getInt("mapreduce.task.partition", -1) == 0)

    // Shared Hadoop Configuration must remain unmutated
    assert(sharedConf.get("rapids.test.key") == "original")
    assert(sharedConf.get("mapreduce.job.id") == null)
    assert(sharedConf.get("mapreduce.task.id") == null)
    assert(sharedConf.get("mapreduce.task.attempt.id") == null)
    assert(sharedConf.get("mapreduce.task.ismap") == null)
    assert(sharedConf.get("mapreduce.task.partition") == null)
  }
}
