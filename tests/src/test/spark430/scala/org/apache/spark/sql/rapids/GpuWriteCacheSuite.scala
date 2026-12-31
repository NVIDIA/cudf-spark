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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.sql.rapids

import com.nvidia.spark.rapids.SparkQueryCompareTestSuite
import org.apache.hadoop.fs.Path

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.classic.Dataset
import org.apache.spark.sql.execution.datasources.{FileIndex, HadoopFsRelation, LogicalRelation, PartitionDirectory}
import org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat
import org.apache.spark.sql.types.{LongType, StructField, StructType}

class GpuWriteCacheSuite extends SparkQueryCompareTestSuite {
  private class SnapshotIndex(override val rootPaths: Seq[Path]) extends FileIndex {
    override val isTimeTravel: Boolean = true
    var refreshCount = 0
    override def listFiles(
        partitionFilters: Seq[Expression],
        dataFilters: Seq[Expression]): Seq[PartitionDirectory] = Nil
    override def inputFiles: Array[String] = Array.empty
    override def refresh(): Unit = refreshCount += 1
    override def sizeInBytes: Long = 0L
    override def partitionSchema: StructType = StructType(Nil)
  }

  test("GPU file writes preserve pinned snapshots and refresh live caches") {
    withGpuSparkSession(spark => {
      withTempPath { path =>
        val dataPath = path.getCanonicalPath
        spark.range(1).write.parquet(dataPath)
        val index = new SnapshotIndex(Seq(new Path(path.toURI)))
        val relation = HadoopFsRelation(
          index, StructType(Nil), StructType(Seq(StructField("id", LongType))), None,
          new ParquetFileFormat, Map.empty)(spark)
        val pinned = Dataset.ofRows(spark, LogicalRelation(relation)).persist()
        val live = spark.read.parquet(dataPath).persist()
        def loaded(frame: Dataset[_]): Boolean = {
          spark.sharedState.cacheManager.lookupCachedData(frame).get
            .cachedRepresentation.cacheBuilder.isCachedColumnBuffersLoaded
        }
        try {
          assert(pinned.count() == 0)
          assert(live.count() == 1)
          assert(loaded(pinned) && loaded(live))

          ExecutionPlanCaptureCallback.startCapture()
          spark.range(1, 2).write.mode("append").parquet(dataPath)
          val plans = ExecutionPlanCaptureCallback.getResultsWithTimeout()
          assert(plans.nonEmpty)
          ExecutionPlanCaptureCallback.assertContains(plans.head, "GpuDataWritingCommandExec")

          assert(loaded(pinned), "A GPU write must preserve an immutable snapshot cache")
          assert(index.refreshCount == 0)
          assert(!loaded(live), "A GPU write must invalidate the live cache")
          assert(live.collect().map(_.getLong(0)).sorted.toSeq == Seq(0L, 1L))

          // An explicit refresh still includes snapshots, matching Spark's public catalog API.
          spark.catalog.refreshByPath(dataPath)
          assert(!loaded(pinned))
          assert(index.refreshCount > 0)
        } finally {
          pinned.unpersist(blocking = true)
          live.unpersist(blocking = true)
        }
      }
    }, new SparkConf().set("spark.sql.sources.useV1SourceList", "parquet"))
  }
}
