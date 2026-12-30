/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package org.apache.iceberg.spark.source

import java.util.Objects

import org.apache.iceberg.SchemaParser
import org.apache.iceberg.spark.source.grouping.TaskGroupPlanner

import org.apache.spark.SparkContext
import org.apache.spark.sql.connector.read.{Batch, InputPartition, PartitionReaderFactory}
import org.apache.spark.util.SerializableConfiguration

class GpuSparkBatch(val parentScan: GpuSparkScan) extends Batch {
  @transient lazy val cpuBatch: Batch = GpuSparkScanAccess.toBatch(parentScan.cpuScan)
  @transient private[source] lazy val planner = new TaskGroupPlanner(this)

  override def createReaderFactory(): PartitionReaderFactory = {
    new GpuReaderFactory(
      parentScan.metrics,
      parentScan.rapidsConf,
      parentScan.queryUsesInputFile,
      // The GPU batch scan exec creates the reader factory after the scan's final planning.
      parentScan.splitTotals.filter(_ => parentScan.plannedForRecording))
  }

  // Spark can ask for the partition count before scheduling the batch. Share the same groups.
  @transient private[source] lazy val cpuPartitions: Array[InputPartition] =
    planner.planInputPartitions()

  override def planInputPartitions(): Array[InputPartition] = {
    val expectedSchema = GpuSparkScanAccess.expectedSchema(cpuBatch)
    val expectedSchemaString = SchemaParser.toJson(expectedSchema)

    // Spark can plan a scan from a background thread where the thread-local active
    // SparkSession is not set. The application SparkContext is not thread-local.
    val sparkContext = SparkContext.getOrCreate()
    val hadoopConf = sparkContext.broadcast(
      new SerializableConfiguration(sparkContext.hadoopConfiguration))

    cpuPartitions.map { partition =>
      new GpuSparkInputPartition(partition,
        parentScan.rapidsConf,
        hadoopConf,
        expectedSchemaString)
    }
  }

  override def hashCode(): Int = {
    Objects.hash(cpuBatch, parentScan)
  }

  override def equals(obj: Any): Boolean = {
    obj match {
      case that: GpuSparkBatch =>
        this.cpuBatch == that.cpuBatch && this.parentScan == that.parentScan
      case _ => false
    }
  }
}
