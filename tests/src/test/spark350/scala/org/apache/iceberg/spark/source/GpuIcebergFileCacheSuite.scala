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
{"spark":["400"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.iceberg.spark.source

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.filecache.{FileCachedMsg, FileCacheLocalityManager}
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.shims.GpuBatchScanExecBase
import org.apache.hadoop.fs.Path
import org.scalatest.concurrent.Eventually._
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.SpanSugar._

import org.apache.spark.SparkConf
import org.apache.spark.sql.DataFrame

class GpuIcebergFileCacheSuite extends AnyFunSuite with IcebergSplitTables {

  override protected def sessionConf(conf: SparkConf): SparkConf = conf
    .set("spark.plugins", "com.nvidia.spark.SQLPlugin")
    .set("spark.cudf.filecache.enabled", "true")

  override protected def padColumn: String = "repeat(cast(id as string), 8)"

  override protected def setUp(body: => Unit): Unit = onCpu(body)

  private def onCpu[T](body: => T): T = {
    spark.conf.set("spark.cudf.sql.enabled", "false")
    try body finally spark.conf.set("spark.cudf.sql.enabled", "true")
  }

  private def partitions(df: DataFrame): Array[GpuSparkInputPartition] = {
    val scan = df.queryExecution.executedPlan.collectFirst { case b: GpuBatchScanExecBase => b }
    assert(scan.isDefined, df.queryExecution.executedPlan.toString)
    scan.get.batch.planInputPartitions().map(_.asInstanceOf[GpuSparkInputPartition])
  }

  test("cache hints favor the two locations covering the most bytes in the partition") {
    val part = partitions(spark.table("local.db.t")).map(_.cpuPartition)
      .maxBy(p => GpuSparkScanAccess.taskGroup(p).tasks().size())
    val files = GpuSparkScanAccess.taskGroup(part).tasks().asScala.map(_.asFileScanTask())
      .groupBy(t => ShimUtils.locationOf(t.file())).toSeq
      .sortBy { case (_, ranges) => ranges.map(_.length()).sum }
    assert(files.size >= 3)
    val smallest = files.head._1
    val largest = files.last._1
    assert(files.head._2.map(_.length()).sum < files.last._2.map(_.length()).sum)
    // The other two candidates each have one file. The larger file wins the second slot.
    val other = Map(smallest -> "third", largest -> "second")
    val locations = GpuSparkInputPartition.preferredLocations(part,
      file => Seq("localhost", "first") ++ other.get(file))
    assert(locations.toSeq == Seq("first", "second"))
    val fallback = part.preferredLocations().toSeq
    assert(GpuSparkInputPartition.preferredLocations(part, _ => Nil).toSeq == fallback)
    assert(GpuSparkInputPartition.preferredLocations(part, _ => Seq("localhost")).toSeq ==
      fallback)
    assert(GpuSparkInputPartition.preferredLocations(part, file => {
      if (file == largest) throw new IllegalStateException("cache unavailable")
      Seq("partial")
    }).toSeq == fallback)
  }

  test("a new GPU read uses advertised cache locations and returns the CPU rows") {
    def read = spark.sql("SELECT id, p FROM local.db.t WHERE p = 1")
    val expected = onCpu(read.collect().toSeq.sortBy(_.getLong(0)))
    val first = read
    val parts = partitions(first)
    assert(parts.nonEmpty)
    assert(first.collect().toSeq.sortBy(_.getLong(0)) == expected)

    // Local files need not be cached. Supply the same notifications as remote footer reads.
    val manager = FileCacheLocalityManager.get
    val location = "executor_worker_1"
    val paths = parts.flatMap { part =>
      GpuSparkScanAccess.taskGroup(part.cpuPartition).tasks().asScala.map { task =>
        new Path(ShimUtils.locationOf(task.asFileScanTask().file())).toString
      }
    }.distinct
    assert(paths.nonEmpty)
    paths.foreach(path => manager.handleMsg(FileCachedMsg(path, location)))
    eventually(timeout(10.seconds), interval(100.millis)) {
      assert(paths.forall(path => manager.getLocations(path).contains(location)))
    }
    val second = read
    val warm = partitions(second)
    assert(warm.nonEmpty && warm.forall(_.preferredLocations().contains(location)))
    val part = warm.head
    val disabled = new GpuSparkInputPartition(part.cpuPartition,
      new RapidsConf(Map.empty[String, String]), part.hadoopConf, part.expectedSchemaStr,
      useCacheLocations = false)
    assert(disabled.preferredLocations().toSeq == part.cpuPartition.preferredLocations().toSeq)
    assert(second.collect().toSeq.sortBy(_.getLong(0)) == expected)
  }
}
