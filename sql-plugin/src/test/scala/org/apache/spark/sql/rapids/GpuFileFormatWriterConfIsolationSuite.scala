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

import java.net.URI
import java.util.Collections

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.{ColumnarOutputWriter, ColumnarOutputWriterFactory}
import com.nvidia.spark.rapids.fileio.FileIOConfig
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.RawLocalFileSystem
import org.apache.hadoop.mapreduce.TaskAttemptContext
import org.mockito.ArgumentCaptor
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{times, verify, when}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

import org.apache.spark.broadcast.Broadcast
import org.apache.spark.internal.io.FileCommitProtocol
import org.apache.spark.internal.io.FileCommitProtocol.TaskCommitMessage
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.util.SerializableConfiguration

class AttemptCheckingFileSystem extends RawLocalFileSystem {
  override def initialize(uri: URI, conf: Configuration): Unit = {
    super.initialize(uri, conf)
    require(uri.getPath == "/" + conf.get("mapreduce.task.attempt.id"))
  }
}

class GpuFileFormatWriterConfIsolationSuite extends AnyFunSuite {

  test("each attempt gets its own task conf and FileIO without changing the job configuration") {
    val sharedConf = new Configuration(false)
    sharedConf.set("rapids.test.key", "original")
    sharedConf.set("fs.check.impl", classOf[AttemptCheckingFileSystem].getName)
    sharedConf.setBoolean("fs.check.impl.disable.cache", true)

    val config = mock[Broadcast[FileIOConfig]]
    when(config.value).thenReturn(new FileIOConfig(
      "HadoopFileIO", Collections.emptyList[(String, String)]().iterator()))
    val capturedFileIOs = ArrayBuffer.empty[RapidsFileIO]
    val factory = mock[ColumnarOutputWriterFactory]
    when(factory.newInstance(any(), any(), any(), any(), any(), any())).thenAnswer { call =>
      val context = call.getArgument[TaskAttemptContext](2)
      val io = call.getArgument[RapidsFileIO](5)
      capturedFileIOs += io
      io.newOutputFile(s"check://local/${context.getTaskAttemptID}")
      mock[ColumnarOutputWriter]
    }

    val col = AttributeReference("a", IntegerType)()
    val description = new GpuWriteJobDescription(
      uuid = "test-job-uuid",
      serializableHadoopConf = new SerializableConfiguration(sharedConf),
      broadcastedFileIOConfig = config,
      outputWriterFactory = factory,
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

    for ((stageId, attemptNum) <- Seq((0, 1), (0, 2))) {
      GpuFileFormatWriter.executeTask(
        description,
        "20260101000000",
        stageId,
        0,
        attemptNum,
        committer,
        Iterator.empty,
        None,
        None,
        Seq.empty)
    }

    val ctxCaptor = ArgumentCaptor.forClass(classOf[TaskAttemptContext])
    verify(committer, times(2)).setupTask(ctxCaptor.capture())
    verify(factory, times(2)).newInstance(any(), any(), any(), any(), any(), any())

    val contexts = ctxCaptor.getAllValues
    assert(contexts.size == 2)
    assert(capturedFileIOs.size == 2)
    assert(capturedFileIOs(0) ne capturedFileIOs(1))

    val firstCtx = contexts.get(0)
    val secondCtx = contexts.get(1)
    assert(firstCtx.getTaskAttemptID.getTaskID == secondCtx.getTaskAttemptID.getTaskID)
    assert(firstCtx.getTaskAttemptID != secondCtx.getTaskAttemptID)
    assert(firstCtx.getConfiguration ne secondCtx.getConfiguration)

    for ((ctx, io) <- Seq((firstCtx, capturedFileIOs(0)), (secondCtx, capturedFileIOs(1)))) {
      val taskConf = ctx.getConfiguration
      val attempt = ctx.getTaskAttemptID
      assert(taskConf ne sharedConf)
      assert(taskConf.get("rapids.test.key") == "original")
      assert(taskConf.get("mapreduce.job.id") == attempt.getJobID.toString)
      assert(taskConf.get("mapreduce.task.id") == attempt.getTaskID.toString)
      assert(taskConf.get("mapreduce.task.attempt.id") == attempt.toString)
      assert(taskConf.getBoolean("mapreduce.task.ismap", false))
      assert(taskConf.getInt("mapreduce.task.partition", -1) == 0)
      io.newOutputFile(s"check://local/$attempt")
    }

    // Shared Hadoop Configuration must remain unmutated
    assert(sharedConf.get("rapids.test.key") == "original")
    assert(sharedConf.get("mapreduce.job.id") == null)
    assert(sharedConf.get("mapreduce.task.id") == null)
    assert(sharedConf.get("mapreduce.task.attempt.id") == null)
    assert(sharedConf.get("mapreduce.task.ismap") == null)
    assert(sharedConf.get("mapreduce.task.partition") == null)
  }
}
