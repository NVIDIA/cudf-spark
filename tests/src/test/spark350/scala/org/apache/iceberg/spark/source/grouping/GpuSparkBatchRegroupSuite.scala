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
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import org.apache.commons.lang3.SerializationUtils
import org.apache.iceberg.{BaseFileScanTask, BaseScanTaskGroup, ContentFile, DataFile, DataFiles,
  DeleteFile, FileFormat, FileMetadata, FileScanTask, PartitionSpec, PartitionSpecParser, ScanTask,
  ScanTaskGroup, Schema, SchemaParser}
import org.apache.iceberg.expressions.{Expression, Expressions => IcebergExpressions,
  ResidualEvaluator}
import org.apache.iceberg.spark.source.{GpuSparkBatch, GpuSparkBatchQueryScan,
  GpuSparkInputPartition, GpuSparkScan, GpuSparkScanAccess, IcebergPlanKey, IcebergSplitTables}
import org.apache.iceberg.types.Types
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.expressions.Expressions
import org.apache.spark.sql.connector.expressions.filter.Predicate
import org.apache.spark.sql.connector.read.{Batch, InputPartition, PartitionReaderFactory, Scan}
import org.apache.spark.sql.execution.datasources.FilePartition
import org.apache.spark.sql.execution.datasources.v2.BatchScanExec

/**
 * Verifies that regrouping preserves file coverage and respects Iceberg's grouping constraints.
 * Synthetic ranges use the same partition context as a real Hadoop-backed Iceberg scan.
 */
class GpuSparkBatchRegroupSuite extends AnyFunSuite with IcebergSplitTables {

  private val kb = 1024L
  private val adaptiveSizing = RapidsConf.ICEBERG_READ_ADAPTIVE_SPLIT_SIZE_ENABLED.key
  private lazy val template = partitionsOf(scanOf(spark.table("local.db.t"))).head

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
      val regrouped = GpuSparkScanAccess.planInputPartitions(scan,
        GpuSparkScanAccess.toBatch(scan), split)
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

  private def gpuScan(scan: Scan, queryUsesInputFile: Boolean = false) = {
    val conf = new RapidsConf(GpuSparkScanAccess.sparkSession(scan).sessionState.conf)
    new GpuSparkBatchQueryScan(scan, conf, queryUsesInputFile)
  }

  private def gpuPartitions(scan: GpuSparkBatchQueryScan): Array[InputPartition] =
    scan.toBatch.planInputPartitions().map(_.asInstanceOf[GpuSparkInputPartition].cpuPartition)

  private val schema = new Schema(Types.NestedField.required(1, "id", Types.IntegerType.get()))
  private val spec = PartitionSpec.builderFor(schema).build()

  private def dataFile(name: String): DataFile = DataFiles.builder(spec)
    .withPath(s"s3://bucket/$name.parquet")
    .withFormat(FileFormat.PARQUET)
    .withFileSizeInBytes(304)
    .withRecordCount(30)
    .withSplitOffsets(Seq[java.lang.Long](4L, 104L, 204L).asJava)
    .build()

  private def ranges(file: DataFile, residual: Expression = IcebergExpressions.alwaysTrue(),
      deletes: Array[DeleteFile] = Array.empty): Seq[FileScanTask] = {
    new BaseFileScanTask(file, deletes, SchemaParser.toJson(schema),
      PartitionSpecParser.toJson(spec), ResidualEvaluator.unpartitioned(residual))
      .split(400).asScala.toSeq
  }

  private def wholeFile(name: String, size: Long,
      deletes: Array[DeleteFile] = Array.empty): FileScanTask = {
    val file = DataFiles.builder(spec).withPath(s"s3://bucket/$name.parquet")
      .withFormat(FileFormat.PARQUET).withFileSizeInBytes(size).withRecordCount(30).build()
    new BaseFileScanTask(file, deletes, SchemaParser.toJson(schema),
      PartitionSpecParser.toJson(spec),
      ResidualEvaluator.unpartitioned(IcebergExpressions.alwaysTrue()))
  }

  private def input(tasks: Seq[FileScanTask]): Array[InputPartition] = {
    val groups = tasks.map { task =>
      new BaseScanTaskGroup[ScanTask](Seq[ScanTask](task).asJava): ScanTaskGroup[ScanTask]
    }
    GpuSparkScanAccess.regroupPartitions(template, groups.asJava)
  }

  private def settings(limit: Long, openCost: Long, parallelism: Int) =
    withSqlConf("spark.sql.files.maxPartitionBytes" -> limit.toString,
        "spark.sql.files.openCostInBytes" -> openCost.toString,
        "spark.sql.files.minPartitionNum" -> parallelism.toString) {
      new SparkAdaptiveGroupingPolicy.Settings(spark)
    }

  private def batchOf(parts: Array[InputPartition]): Batch = new Batch {
    override def planInputPartitions(): Array[InputPartition] = parts
    override def createReaderFactory(): PartitionReaderFactory = fail("unexpected read")
  }

  private def plan(limit: Long, openCost: Long = 0L, parallelism: Int = 1)
      (parts: Array[InputPartition]): Array[InputPartition] =
    new SparkAdaptiveGroupingPolicy(batchOf(parts), settings(limit, openCost, parallelism))
      .planInputPartitions()

  private def packed(parts: Array[InputPartition]) =
    groupsOf(parts).map(_.tasks().asScala.map(_.asFileScanTask()).toSeq)

  test("adaptive sizing counts each file once and survives serialization") {
    val tasks = ranges(dataFile("ranges"))
    // One 304-byte file plus 20 bytes of open cost at parallelism two gives 162 bytes.
    // Charging the full file for each of its three ranges would merge all three.
    val adaptive = SerializationUtils.clone(settings(1000, openCost = 20, parallelism = 2))
    val parts = new SparkAdaptiveGroupingPolicy(batchOf(input(tasks)), adaptive)
      .planInputPartitions()
    assert(parts.length == 3)
    assert(cpuTasks(parts) == tasks)
    // A single selected range still contributes the whole file: (304 + 100) / 2 = 202.
    val partial = input(Seq(tasks.head, wholeFile("other", 100)))
    assert(plan(1000, parallelism = 2)(partial).length == 1)
    val shipped = SerializationUtils.clone(parts.head)
    assert(GpuSparkScanAccess.table(shipped).name() == GpuSparkScanAccess.table(template).name())
    assert(GpuSparkScanAccess.isCaseSensitive(shipped) ==
      GpuSparkScanAccess.isCaseSensitive(template))
    assert(GpuSparkScanAccess.taskGroup(shipped).sizeBytes() == 100L)
  }

  test("coalesce adjacent ranges before packing different files together") {
    val a = ranges(dataFile("a"))
    val b = ranges(dataFile("b"))
    val original = a.zip(b).flatMap { case (left, right) => Seq(right, left) }
    val parts = plan(600)(input(original))
    assert(parts.length == 1)
    val merged = cpuTasks(parts)
    assert(merged.map(t => (t.file(), t.start(), t.length())) ==
      Seq((a.head.file(), 4L, 300L), (b.head.file(), 4L, 300L)))
    assert(coverage(original) == coverage(merged))
  }

  test("a GPU batch packs files across the original Iceberg partitions") {
    withSqlConf(adaptiveSizing -> "true", "spark.sql.files.minPartitionNum" -> "1",
        "spark.sql.files.openCostInBytes" -> "4096") {
      // Force a group per file in Iceberg.
      val df = spark.read.option("file-open-cost", "134217728").table("local.db.t")
      val scan = scanOf(df)
      val original = partitionsOf(scan)
      assert(original.length > 1)
      val planned = gpuPartitions(gpuScan(scan))
      assert(planned.length == 1)
      assert(cpuTasks(planned).map(t => locationOf(t.file())).distinct.size > 1)
      assert(coverage(cpuTasks(planned)) == coverage(cpuTasks(original)))
    }
  }

  test("preserve gaps, differing residuals, delete associations and oversized ranges") {
    val file = dataFile("filtered")
    val original = ranges(file)
    val lower = ranges(file, IcebergExpressions.lessThan("id", Int.box(10))).head
    val upper = ranges(file, IcebergExpressions.greaterThan("id", Int.box(20)))(1)
    val withDelete = ranges(file, deletes = Array(deleteFile(10)))(1)
    for (tasks <- Seq(Seq(original.head, original.last), Seq(lower, upper),
        Seq(original.head, withDelete))) {
      assert(cpuTasks(plan(500)(input(tasks))).toSet == tasks.toSet)
    }
    assert(packed(plan(50)(input(original))).map(_.size) == Seq(1, 1, 1))
    val largeDelete = ranges(file, deletes = Array(deleteFile(220))).take(2)
    assert(cpuTasks(plan(199)(input(largeDelete))).size == 2)
    val merged = cpuTasks(plan(200)(input(largeDelete)))
    assert(merged.size == 1 && merged.head.length() == 200)
    assert(merged.head.deletes() == largeDelete.head.deletes())
  }

  private def deleteFile(size: Long): DeleteFile =
    FileMetadata.deleteFileBuilder(spec).ofPositionDeletes()
      .withPath("s3://bucket/delete.parquet").withFormat(FileFormat.PARQUET)
      .withRecordCount(1).withFileSizeInBytes(size).build()

  test("next-fit decreasing uses stable ties and never backfills earlier groups") {
    val files = Seq(30L, 70L, 20L, 60L).map(size => wholeFile(s"size-$size", size))
    val groups = packed(plan(100)(input(files)))
    assert(groups.map(_.map(_.length())) == Seq(Seq(70L), Seq(60L, 30L), Seq(20L)))
    val sorted = Seq("a", "b", "c").map(name => wholeFile(name, 100))
    assert(packed(plan(200)(input(sorted.reverse))) == sorted.grouped(2).toSeq)
  }

  test("size, sort and pack data ranges independently of delete bytes and open costs") {
    val shared = deleteFile(1000)
    val a = wholeFile("a", 100)
    val b = wholeFile("b", 80, Array(shared))
    val files = input(Seq(b, a))
    // Charge one open cost for the first range before testing the second for fit.
    assert(packed(plan(200, 20)(files)) == Seq(Seq(a, b)))
    assert(plan(199, 20)(files).length == 2)
    // Two data files total 180 bytes. Including even one delete would raise the target
    // above 180 at parallelism two and allow the two ranges to share a partition.
    val both = input(Seq(wholeFile("a", 100, Array(shared)), b))
    assert(plan(1000, parallelism = 2)(both).length == 2)
    assert(plan(200, 20)(both).length == 1)
  }

  test("maxPartitionNum repacks the same nine files as Spark Parquet") {
    val mb = 1024 * kb
    val limit = 4 * mb
    val tasks = (1 to 9).map(i => wholeFile(s"file-$i", mb))
    val partitions = input(tasks)
    val files = tasks.map { task =>
      PartitionedFileUtilsShim.newPartitionedFile(InternalRow.empty, locationOf(task.file()),
        task.start(), task.length())
    }
    def check(expected: Seq[Int]): Unit = {
      val parquet = FilePartition.getFilePartitions(spark, files, limit)
      assert(parquet.map(_.files.length) == expected)
      assert(packed(plan(limit, limit)(partitions)).map(_.size) == expected)
    }
    withSqlConf("spark.sql.files.openCostInBytes" -> limit.toString) {
      check(Seq.fill(9)(1))
      withSqlConf("spark.sql.files.maxPartitionNum" -> "9")(check(Seq.fill(9)(1)))
      withSqlConf("spark.sql.files.maxPartitionNum" -> "2")(check(Seq(5, 4)))
    }
  }

  test("respect the open cost floor, maximum partition size and zero target fallback") {
    val tasks = input(ranges(dataFile("a")))
    assert(cpuTasks(plan(1000, 200, 1000)(tasks)).map(_.length()) == Seq(200L, 100L))
    assert(cpuTasks(plan(200)(tasks)).map(_.length()) == Seq(200L, 100L))
    assert(plan(1000, 0, 1000)(tasks) eq tasks)
    val empty = Array.empty[InputPartition]
    assert(plan(1000)(empty) eq empty)
  }

  test("runtime filtering invalidates the planned batch and recomputes the adaptive target") {
    withSqlConf(adaptiveSizing -> "true", "spark.sql.files.openCostInBytes" -> "4096",
        "spark.sql.files.minPartitionNum" -> "2", "spark.sql.shuffle.partitions" -> "321") {
      val scan = scanOf(spark.table("local.db.t"))
      val gpu = gpuScan(scan)
      def checkPlan(): Long = {
        val actual = gpuPartitions(gpu)
        assert(gpu.outputPartitioning().numPartitions() == actual.length)
        assert(gpu.taskGroups().map(_.sizeBytes()) == groupsOf(actual).map(_.sizeBytes()))
        assert(coverage(cpuTasks(actual)) == coverage(cpuTasks(partitionsOf(scan))))
        groupsOf(actual).map(_.sizeBytes()).max
      }
      val before = checkPlan()
      val batch = gpu.toBatch
      assert(gpu.toBatch eq batch)
      gpu.filter(Array(new Predicate("IN", Array(Expressions.column("p"), Expressions.literal(1)))))
      assert(!(gpu.toBatch eq batch))
      assert(checkPlan() < before)
    }
  }

  test("input file expressions preserve Iceberg groups even with adaptive sizing enabled") {
    withSqlConf(adaptiveSizing -> "true", "spark.sql.files.maxPartitionBytes" -> "16384") {
      val scan = scanOf(spark.table("local.db.t"))
      val original = partitionsOf(scan)
      assert(gpuPartitions(gpuScan(scan)).length > original.length)
      val inputFile = gpuScan(scan, queryUsesInputFile = true)
      assert(groupsOf(gpuPartitions(inputFile)).map(_.sizeBytes()) ==
        groupsOf(original).map(_.sizeBytes()))
    }
  }

  test("two sessions can choose different GPU grouping for the same Iceberg table") {
    def checkGrouping(session: SparkSession, enabled: Boolean): Unit = {
      // Keep native groups distinct so that the GPU policy choice is observable.
      val scan = scanOf(session.read.option("file-open-cost", "134217728").table("local.db.t"))
      val original = partitionsOf(scan)
      assert(original.length > 1)
      val planned = gpuPartitions(gpuScan(scan))
      assert(planned.length == (if (enabled) 1 else original.length))
      assert(coverage(cpuTasks(planned)) == coverage(cpuTasks(original)))
    }

    val first = spark.newSession()
    val second = spark.newSession()
    Seq(first, second).foreach { session =>
      session.conf.set("spark.sql.files.minPartitionNum", "1")
      session.conf.set("spark.sql.files.openCostInBytes", "4096")
    }
    val icebergSizing = "spark.sql.iceberg.read.adaptive-split-size.enabled"
    first.conf.set(icebergSizing, "false")
    second.conf.set(icebergSizing, "true")
    val prop = "read.split.adaptive-size.enabled"
    spark.sql(s"ALTER TABLE local.db.t SET TBLPROPERTIES ('$prop'='false')")
    try {
      checkGrouping(first, enabled = false)
      first.conf.set(adaptiveSizing, "true")
      checkGrouping(first, enabled = true)

      spark.sql(s"ALTER TABLE local.db.t SET TBLPROPERTIES ('$prop'='true')")
      checkGrouping(second, enabled = false)
      second.conf.set(adaptiveSizing, "false")
      checkGrouping(second, enabled = false)
      checkGrouping(first, enabled = true)
    } finally {
      spark.sql(s"ALTER TABLE local.db.t UNSET TBLPROPERTIES ('$prop')")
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
    def regroup(scan: Scan) = GpuSparkScanAccess.planInputPartitions(scan,
      GpuSparkScanAccess.toBatch(scan), math.max(16 * kb, listedOf(scan) / 4))
    val full = scanOf(spark.table("local.db.t"))
    val one = scanOf(spark.sql("SELECT * FROM local.db.t WHERE p = 1"))
    val fullParts = regroup(full)
    val oneParts = regroup(one)
    assert(listedOf(one) < listedOf(full) / 2)
    // The learned split follows the bytes read, so the two scans got different splits.
    assert(cpuTasks(oneParts).map(t => locationOf(t.file())).toSet.size <
      cpuTasks(fullParts).map(t => locationOf(t.file())).toSet.size)
    assert(groupsOf(oneParts).map(_.sizeBytes()).max < groupsOf(fullParts).map(_.sizeBytes()).max)
  }

  test("Iceberg split sizes do not block opt-in GPU packing") {
    withSqlConf("spark.sql.files.minPartitionNum" -> "1",
        "spark.sql.files.openCostInBytes" -> "4096",
        "spark.sql.iceberg.read.split-size" -> "65536") {
      val scan = scanOf(spark.read.option("SPLIT-SIZE", "65536").table("local.db.t"))
      val original = partitionsOf(scan)
      assert(original.length > 1)
      assert(groupsOf(gpuPartitions(gpuScan(scan))).map(_.sizeBytes()) ==
        groupsOf(original).map(_.sizeBytes()))
      withSqlConf(adaptiveSizing -> "true") {
        val planned = gpuPartitions(gpuScan(scan))
        assert(planned.length == 1)
        assert(coverage(cpuTasks(planned)) == coverage(cpuTasks(original)))
      }
    }
  }

  test("history neither sizes nor records partition-key-grouped or delete-file scans") {
    assert(GpuSparkScan.sizable(scanOf(spark.table("local.db.t"))))
    val mor = scanOf(spark.table("local.db.mor"))
    assert(GpuSparkScan.sizable(mor))
    assert(GpuSparkScanAccess.hasDeletes(GpuSparkScanAccess.tasks(mor)))
    withSqlConf("spark.sql.iceberg.planning.preserve-data-grouping" -> "true") {
      val scan = scanOf(spark.table("local.db.t"))
      assert(!GpuSparkScanAccess.groupingKeyType(scan).fields().isEmpty,
        "fixture does not group by partition key")
      assert(!GpuSparkScan.sizable(scan))
    }
  }

  test("preserve Iceberg locality") {
    val scan = scanOf(spark.read.option("locality", "true").table("local.db.t"))
    val original = partitionsOf(scan)
    assert(original.exists(_.preferredLocations().nonEmpty))
    assert(plan(1000)(original) eq original)
  }

  test("native partition reporting defers materialization until execution") {
    val scan = scanOf(spark.table("local.db.t"))
    var created = 0
    val gpu = new GpuSparkBatchQueryScan(scan, new RapidsConf(Map.empty[String, String]), false) {
      override lazy val toBatch: GpuSparkBatch = new GpuSparkBatch(this) {
        override lazy val cpuBatch: Batch = {
          created += 1
          GpuSparkScanAccess.toBatch(scan)
        }
      }
    }
    val count = gpu.outputPartitioning().numPartitions()
    assert(count == gpu.taskGroups().size)
    assert(created == 0)
    assert(gpu.toBatch.cpuPartitions.length == count)
    assert(created == 1)
  }

  test("the planner returns the original batch partitions when regrouping fails") {
    val gpu = withSqlConf(adaptiveSizing -> "true") {
      gpuScan(scanOf(spark.table("local.db.t")))
    }
    var attempted = false
    val original = Array[InputPartition](new InputPartition {
      override def preferredLocations(): Array[String] = {
        attempted = true
        throw new IllegalStateException("cannot read locations")
      }
    })
    var calls = 0
    val batch = new GpuSparkBatch(gpu) {
      override lazy val cpuBatch: Batch = new Batch {
        override def planInputPartitions(): Array[InputPartition] = {
          calls += 1
          original
        }
        override def createReaderFactory(): PartitionReaderFactory = fail("unexpected read")
      }
    }
    assert(batch.cpuPartitions eq original)
    assert(calls == 1)
    assert(attempted)
  }

  test("with scan-split history off the GPU scan has no key and records nothing") {
    val gpuScan = new GpuSparkBatchQueryScan(scanOf(spark.table("local.db.t")),
      new RapidsConf(Map.empty[String, String]), false)
    assert(gpuScan.historyKey().isEmpty)
    assert(gpuScan.splitTotals.isEmpty)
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
