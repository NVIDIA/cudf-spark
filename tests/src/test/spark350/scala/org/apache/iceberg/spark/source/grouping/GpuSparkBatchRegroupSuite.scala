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
package org.apache.iceberg.spark.source.grouping

import scala.annotation.nowarn
import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.RapidsConf
import com.nvidia.spark.rapids.perf.PlanKey
import org.apache.iceberg.ContentFile
import org.apache.iceberg.spark.source.{GpuSparkBatchQueryScan, GpuSparkInputPartition,
  GpuSparkScan, GpuSparkScanAccess, IcebergPlanKey, IcebergSplitTables}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.connector.expressions.Expressions
import org.apache.spark.sql.connector.expressions.filter.Predicate
import org.apache.spark.sql.connector.read.{InputPartition, Scan}
import org.apache.spark.sql.execution.datasources.v2.BatchScanExec

/**
 * Regrouping a stock Iceberg scan's planned tasks by a learned split: the same files and bytes in
 * new groups, and every case that must keep Iceberg's own groups. The learned split is injected,
 * so no history store is needed. A hadoop `SparkCatalog`, not the plugin's catalog, is used.
 */
class GpuSparkBatchRegroupSuite extends AnyFunSuite with IcebergSplitTables {

  private val kb = 1024L
  private val adaptive = new SparkAdaptiveGroupingPolicy

  override protected def padColumn: String = "md5(cast(id as string))"

  /** A data or delete file's location; Iceberg 1.6 has no `location()`. */
  private def locationOf(file: ContentFile[_]): String =
    (file.path(): @nowarn("cat=deprecation")).toString

  private def scanOf(df: DataFrame): Scan =
    df.queryExecution.sparkPlan.collectFirst { case b: BatchScanExec => b.scan }.get

  private def partitionsOf(scan: Scan): Array[InputPartition] =
    GpuSparkScanAccess.toBatch(scan).planInputPartitions()

  private def listedOf(scan: Scan): Long =
    GpuSparkScanAccess.dataBytes(GpuSparkScanAccess.tasks(scan))

  private def regroup(scan: Scan, decide: (Long, Long) => Long) =
    TaskGroupPlanner.regroup(scan, GpuSparkScanAccess.toBatch(scan),
      () => (_, tasks, split) => decide(GpuSparkScanAccess.dataBytes(tasks), split))

  private def groupsOf(parts: Array[InputPartition]) =
    parts.toSeq.map(p => GpuSparkScanAccess.taskGroup(p))

  private def cpuTasks(parts: Array[InputPartition]) =
    parts.toSeq.flatMap(p => GpuSparkScanAccess.taskGroup(p).tasks().asScala)
      .map(_.asFileScanTask())

  /**
   * Per data file, where its pieces end (their lengths plus the first start; splits begin at a
   * file's first row group, not at byte 0), and the delete files it is read with.
   */
  private def coverage(tasks: Seq[org.apache.iceberg.FileScanTask]) = {
    val ends = tasks.groupBy(t => locationOf(t.file())).map { case (file, pieces) =>
      file -> (pieces.map(_.length()).sum + pieces.map(_.start()).min)
    }
    val deletes = tasks.groupBy(t => locationOf(t.file())).map { case (file, pieces) =>
      file -> pieces.flatMap(_.deletes().asScala.map(locationOf(_))).toSet
    }
    (ends, deletes)
  }

  test("regrouped partitions read exactly the planned files, bytes and locations") {
    val split = 32 * kb
    for ((name, df) <- Seq(
        "plain" -> spark.table("local.db.t"),
        "locality" -> spark.read.option("locality", "true").table("local.db.t"))) {
      val scan = scanOf(df)
      val parts = partitionsOf(scan)
      val regrouped = regroup(scan, (_, _) => split).get
      assert(regrouped.length > parts.length, s"$name: ${parts.length} -> ${regrouped.length}")
      assert(coverage(cpuTasks(regrouped)) == coverage(cpuTasks(parts)), name)
      // No group is bigger than the split, except a lone piece that is itself that big.
      assert(groupsOf(regrouped).forall(g => g.sizeBytes() <= split || g.tasks().size() == 1),
        name)
      if (name == "locality") {
        assert(parts.exists(_.preferredLocations().nonEmpty), "fixture has no locations")
        assert(regrouped.forall(_.preferredLocations().nonEmpty), name)
      }
    }
  }

  private def gpuScan(scan: Scan) =
    new GpuSparkBatchQueryScan(scan, new RapidsConf(Map.empty[String, String]), false)

  private def gpuPartitions(scan: GpuSparkBatchQueryScan): Array[InputPartition] =
    scan.toBatch.planInputPartitions().map(_.asInstanceOf[GpuSparkInputPartition].cpuPartition)

  test("adaptive sizing counts distinct selected files and uses Spark scan parallelism") {
    withSqlConf("spark.sql.files.openCostInBytes" -> "4096",
        "spark.sql.files.minPartitionNum" -> "7", "spark.sql.shuffle.partitions" -> "321") {
      val scan = scanOf(spark.table("local.db.t"))
      val gpu = gpuScan(scan)
      def checkTarget(): Long = {
        val tasks = GpuSparkScanAccess.tasks(scan).asScala.toSeq
        val expected = (listedOf(scan) + tasks.size * 4096L) / 7
        val original = GpuSparkScanAccess.splitSize(scan)
        assert(adaptive.splitSize(spark, (tasks ++ tasks).asJava, original) == expected)
        val atTarget = GpuSparkScanAccess.planInputPartitions(scan,
          GpuSparkScanAccess.toBatch(scan), expected)
        val actual = gpuPartitions(gpu)
        assert(groupsOf(actual).map(_.sizeBytes()) == groupsOf(atTarget).map(_.sizeBytes()))
        assert(coverage(cpuTasks(actual)) == coverage(cpuTasks(partitionsOf(scan))))
        expected
      }
      val before = checkTarget()
      gpu.filter(Array(new Predicate("IN", Array(Expressions.column("p"), Expressions.literal(1)))))
      assert(checkTarget() < before)
    }
  }

  test("the adaptive target respects Spark's open cost floor and maximum partition size") {
    val tasks = GpuSparkScanAccess.tasks(scanOf(spark.table("local.db.t")))
    withSqlConf("spark.sql.files.openCostInBytes" -> "4096",
        "spark.sql.files.maxPartitionBytes" -> "65536") {
      withSqlConf("spark.sql.files.minPartitionNum" -> "100000") {
        assert(adaptive.splitSize(spark, tasks, 1L) == 4096L)
      }
      withSqlConf("spark.sql.files.minPartitionNum" -> "1") {
        assert(adaptive.splitSize(spark, tasks, 1L) == 65536L)
        assert(adaptive.splitSize(spark, Nil.asJava, 1024L) == 1024L)
      }
    }
  }

  test("explicit split sizes and disabled adaptive sizing retain the original partitions") {
    def check(scan: Scan): Unit = {
      assert(!GpuSparkScanAccess.usesAdaptiveSplitSize(scan))
      assert(groupsOf(gpuPartitions(gpuScan(scan))).map(_.sizeBytes()) ==
        groupsOf(partitionsOf(scan)).map(_.sizeBytes()))
    }
    withSqlConf("spark.sql.files.maxPartitionBytes" -> "16384") {
      val scan = scanOf(spark.table("local.db.t"))
      val inputFile = new GpuSparkBatchQueryScan(scan, new RapidsConf(Map.empty[String, String]),
        queryUsesInputFile = true)
      assert(groupsOf(gpuPartitions(inputFile)).map(_.sizeBytes()) ==
        groupsOf(partitionsOf(scan)).map(_.sizeBytes()))
      check(scanOf(spark.read.option("split-size", (64 * kb).toString).table("local.db.t")))
      val prop = "read.split.adaptive-size.enabled"
      spark.sql(s"ALTER TABLE local.db.t SET TBLPROPERTIES ('$prop'='false')")
      try check(scanOf(spark.table("local.db.t"))) finally {
        spark.sql(s"ALTER TABLE local.db.t UNSET TBLPROPERTIES ('$prop')")
      }
    }
  }

  test("the split compared against is Iceberg's, after its adaptive sizing") {
    withSqlConf("spark.sql.shuffle.partitions" -> "321") {
      val scan = scanOf(spark.table("local.db.t"))
      val icebergSplit = GpuSparkScanAccess.splitSize(scan)
      // The fixture is small enough for adaptive sizing to shrink the configured split.
      assert(icebergSplit < GpuSparkScanAccess.readConf(scan).splitSize())
      val atIcebergSplit = GpuSparkScanAccess.planInputPartitions(scan,
        GpuSparkScanAccess.toBatch(scan), icebergSplit)
      assert(groupsOf(atIcebergSplit).map(_.sizeBytes()) ==
        groupsOf(partitionsOf(scan)).map(_.sizeBytes()))
    }
  }

  test("a filtered scan is sized from the bytes it reads after pruning") {
    val seen = scala.collection.mutable.Map.empty[String, (Long, Long)]
    def decide(key: String)(listed: Long, icebergSplit: Long): Long = {
      seen(key) = (listed, icebergSplit)
      math.max(16 * kb, listed / 4)
    }
    val full = scanOf(spark.table("local.db.t"))
    val one = scanOf(spark.sql("SELECT * FROM local.db.t WHERE p = 1"))
    val fullParts = regroup(full, decide("full")).get
    val oneParts = regroup(one, decide("one")).get
    assert(seen("one")._1 < seen("full")._1 / 2, s"$seen")
    assert(seen("full")._2 == GpuSparkScanAccess.splitSize(full))
    // The learned split follows the bytes read, so the two scans got different splits.
    assert(cpuTasks(oneParts).map(t => locationOf(t.file())).toSet.size <
      cpuTasks(fullParts).map(t => locationOf(t.file())).toSet.size)
    assert(groupsOf(oneParts).map(_.sizeBytes()).max < groupsOf(fullParts).map(_.sizeBytes()).max)
  }

  test("a session-level split size does not keep Iceberg's groups") {
    withSqlConf("spark.sql.iceberg.read.split-size" -> (64 * kb).toString) {
      assert(regroup(scanOf(spark.table("local.db.t")), (_, split) => split / 2).isPresent)
    }
  }

  test("history neither sizes nor records partition-key-grouped or delete-file scans") {
    assert(GpuSparkScan.sizable(scanOf(spark.table("local.db.t"))))
    // A split-size read option keeps Iceberg's groups, but the scan is still recorded.
    assert(GpuSparkScan.sizable(
      scanOf(spark.read.option("split-size", (64 * kb).toString).table("local.db.t"))))
    assert(TaskGroupPlanner.withoutDeletes(scanOf(spark.table("local.db.t"))))
    assert(!TaskGroupPlanner.withoutDeletes(scanOf(spark.table("local.db.mor"))))
    withSqlConf("spark.sql.iceberg.planning.preserve-data-grouping" -> "true") {
      val scan = scanOf(spark.table("local.db.t"))
      assert(!GpuSparkScanAccess.groupingKeyType(scan).fields().isEmpty,
        "fixture does not group by partition key")
      assert(!GpuSparkScan.sizable(scan))
    }
  }

  test("Iceberg's groups are kept when there is nothing to regroup by or it is not safe") {
    val notAsked: (Long, Long) => Long = (_, _) => fail("the decision must not be asked")
    def table = scanOf(spark.table("local.db.t"))
    val cases: Seq[(String, () => java.util.Optional[Array[InputPartition]])] = Seq(
      "no learned split" -> (() => regroup(table, (_, split) => split)),
      "a failing decision" -> (() =>
        regroup(table, (_, _) => throw new IllegalStateException("history store down"))),
      "an explicit split-size read option, in any case" -> (() => regroup(
        scanOf(spark.read.option("SPLIT-SIZE", (64 * kb).toString).table("local.db.t")),
        notAsked)))
    for ((name, run) <- cases) {
      assert(!run().isPresent, name)
    }
  }

  test("with scan-split history off the GPU scan has no key and records nothing") {
    val gpuScan = new GpuSparkBatchQueryScan(scanOf(spark.table("local.db.t")),
      new RapidsConf(Map.empty[String, String]), false)
    assert(gpuScan.historyKey().isEmpty)
    assert(gpuScan.splitTotals.isEmpty)
  }

  private def withSqlConf[T](pairs: (String, String)*)(body: => T): T = {
    val old = pairs.map { case (k, _) => k -> spark.conf.getOption(k) }
    pairs.foreach { case (k, v) => spark.conf.set(k, v) }
    try body finally old.foreach {
      case (k, Some(v)) => spark.conf.set(k, v)
      case (k, None) => spark.conf.unset(k)
    }
  }

  private def keyOf(df: DataFrame): PlanKey = {
    val scan = scanOf(df)
    val table = GpuSparkScanAccess.table(scan)
    IcebergPlanKey.of(table.name(), table.uuid().toString, scan.readSchema(),
      GpuSparkScanAccess.filterExpressions(scan).asScala.toSeq, Nil).get
  }

  test("a real scan's pushed filters key by their shape and values, in any order") {
    val t = spark.table("local.db.t")
    val first = keyOf(t.where("p = 1 and id > 5"))
    assert(keyOf(t.where("id > 5 and p = 1")) == first)
    val otherDay = keyOf(t.where("p = 2 and id > 5"))
    assert(otherDay.plan == first.plan && otherDay.literals != first.literals)
  }
}
