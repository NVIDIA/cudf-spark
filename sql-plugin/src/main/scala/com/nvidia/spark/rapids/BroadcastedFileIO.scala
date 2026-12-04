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

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.fileio.FileIOConfig
import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO

import org.apache.spark.TaskContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.sql.SparkSession
import org.apache.spark.util.SerializableConfiguration

final class BroadcastedFileIO(
    broadcastedFileIOConfig: Broadcast[FileIOConfig],
    broadcastedConf: Broadcast[SerializableConfiguration]) extends Serializable {

  // Defer Hadoop configuration access and FileIO construction until a task needs them (#13353).
  @transient lazy val fileIO: RapidsFileIO =
    BroadcastedFileIO.registerForTaskCleanup(
      broadcastedFileIOConfig.value.load(broadcastedConf.value.value))
}

object BroadcastedFileIO {
  def apply(
      rapidsConf: RapidsConf,
      broadcastedConf: Broadcast[SerializableConfiguration]): BroadcastedFileIO = {
    new BroadcastedFileIO(
      SparkSession.active.sparkContext.broadcast(rapidsConf.fileIOConfig),
      broadcastedConf)
  }

  def registerForTaskCleanup(io: RapidsFileIO): RapidsFileIO = {
    io match {
      case closeable: AutoCloseable =>
        Option(TaskContext.get()).foreach { tc =>
          tc.addTaskCompletionListener[Unit](_ => closeable.close())
        }
      case _ =>
    }
    io
  }
}
