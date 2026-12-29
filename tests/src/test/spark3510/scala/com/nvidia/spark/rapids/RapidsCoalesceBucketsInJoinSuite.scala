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
{"spark":["3510"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.optimizer.{BuildLeft, BuildRight, ReorderJoin}
import org.apache.spark.sql.execution.{FileSourceScanExec, SparkPlan}
import org.apache.spark.sql.execution.exchange.ShuffleExchangeLike
import org.apache.spark.sql.execution.joins.{ShuffledHashJoinExec, SortMergeJoinExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExec,
  GpuBroadcastNestedLoopJoinExec}

class RapidsCoalesceBucketsInJoinSuite extends SparkQueryCompareTestSuite {

  private sealed trait NestedJoin {
    def name: String
    def condition(buildAlias: String, streamAlias: String): String
  }

  private case object BroadcastHash extends NestedJoin {
    override val name: String = "bhj"
    override def condition(buildAlias: String, streamAlias: String): String =
      s"$buildAlias.k = $streamAlias.k"
  }

  private case object BroadcastNestedLoop extends NestedJoin {
    override val name: String = "bnlj"
    override def condition(buildAlias: String, streamAlias: String): String =
      s"$buildAlias.k <= $streamAlias.k"
  }

  private sealed trait NestedBuildSide {
    def name: String
    def expectedGpuBuildSide: GpuBuildSide
  }

  private case object NestedBuildLeft extends NestedBuildSide {
    override val name: String = "build-left"
    override val expectedGpuBuildSide: GpuBuildSide = GpuBuildLeft
  }

  private case object NestedBuildRight extends NestedBuildSide {
    override val name: String = "build-right"
    override val expectedGpuBuildSide: GpuBuildSide = GpuBuildRight
  }

  private sealed trait ParentJoin {
    def name: String
    def hint: String
    def joinClause: String
  }

  private case object SortMerge extends ParentJoin {
    override val name: String = "smj"
    override val hint: String = "MERGE(nested, other)"
    override val joinClause: String = "LEFT OUTER JOIN"
  }

  private case object ShuffledHashBuildRight extends ParentJoin {
    override val name: String = "shj-build-right"
    override val hint: String = "SHUFFLE_HASH(other)"
    override val joinClause: String = "LEFT OUTER JOIN"
  }

  private case object ShuffledHashBuildLeft extends ParentJoin {
    override val name: String = "shj-build-left"
    override val hint: String = "SHUFFLE_HASH(nested)"
    override val joinClause: String = "INNER JOIN"
  }

  private case class Scenario(
      name: String,
      buildTable: String,
      streamTable: String,
      coalesceEnabled: Boolean,
      maxBucketRatio: Int,
      expectedStreamBuckets: Option[Int],
      expectNoShuffle: Boolean)

  private val tablePrefix = "rapids_coalesce_buckets_"
  private val build16 = tablePrefix + "build16"
  private val build100 = tablePrefix + "build100"
  private val inner100a = tablePrefix + "inner100a"
  private val inner100b = tablePrefix + "inner100b"
  private val stream12 = tablePrefix + "stream12"
  private val stream16 = tablePrefix + "stream16"
  private val stream64 = tablePrefix + "stream64"
  private val stream100 = tablePrefix + "stream100"
  private val other8 = tablePrefix + "other8"

  private val allTables = Seq(
    build16, build100, inner100a, inner100b,
    stream12, stream16, stream64, stream100, other8)

  override def beforeAll(): Unit = {
    super.beforeAll()
    withCpuSparkSession(setupTables)
  }

  override def afterAll(): Unit = {
    try {
      withCpuSparkSession { spark =>
        allTables.foreach(table => spark.sql(s"DROP TABLE IF EXISTS $table"))
      }
    } finally {
      super.afterAll()
    }
  }

  private def testConf(
      aqeEnabled: Boolean,
      coalesceEnabled: Boolean,
      maxBucketRatio: Int): SparkConf = {
    new SparkConf()
      .set(SQLConf.ADAPTIVE_EXECUTION_ENABLED.key, aqeEnabled.toString)
      .set(SQLConf.AUTO_BROADCASTJOIN_THRESHOLD.key, "-1")
      .set(SQLConf.COALESCE_BUCKETS_IN_JOIN_ENABLED.key, coalesceEnabled.toString)
      .set(SQLConf.COALESCE_BUCKETS_IN_JOIN_MAX_BUCKET_RATIO.key,
        maxBucketRatio.toString)
      .set(SQLConf.OPTIMIZER_EXCLUDED_RULES.key, ReorderJoin.ruleName)
      .set(SQLConf.SHUFFLE_PARTITIONS.key, "8")
  }

  private def writeBucketedTable(
      spark: SparkSession,
      table: String,
      numBuckets: Int,
      rows: Seq[(Int, Int, String)]): Unit = {
    import spark.implicits._
    rows.toDF("i", "k", "v")
      .write
      .bucketBy(numBuckets, "i")
      .sortBy("i")
      .saveAsTable(table)
  }

  private def setupTables(spark: SparkSession): Unit = {
    allTables.foreach(table => spark.sql(s"DROP TABLE IF EXISTS $table"))
    val pickedKey = spark.range(0, 4000)
      .selectExpr("CAST(id AS INT) AS i")
      .where("pmod(pmod(hash(i), 100), 8) <> pmod(hash(i), 8)")
      .orderBy("i")
      .head()
      .getInt(0)

    writeBucketedTable(spark, build16, 16, Seq((0, 1, "build16")))
    writeBucketedTable(spark, build100, 100, Seq((0, 1, "build100")))
    writeBucketedTable(spark, inner100a, 100, Seq((pickedKey, 1, "inner100a")))
    writeBucketedTable(spark, inner100b, 100, Seq((pickedKey, 1, "inner100b")))
    writeBucketedTable(spark, stream12, 12, Seq((pickedKey, 1, "stream12")))
    writeBucketedTable(spark, stream16, 16, Seq((pickedKey, 1, "stream16")))
    writeBucketedTable(spark, stream64, 64, Seq((pickedKey, 1, "stream64")))
    writeBucketedTable(spark, stream100, 100, Seq((pickedKey, 1, "stream100")))
    writeBucketedTable(spark, other8, 8, Seq((pickedKey, 1, "other8")))
  }

  private def nestedQuery(
      buildRelation: String,
      streamTable: String,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide): String = {
    val (left, right, buildAlias, streamAlias) = buildSide match {
      case NestedBuildLeft =>
        (s"$buildRelation build", s"$streamTable stream", "build", "stream")
      case NestedBuildRight =>
        (s"$streamTable stream", s"$buildRelation build", "build", "stream")
    }
    s"""
       |SELECT /*+ BROADCAST(build) */ stream.i, stream.v
       |FROM $left
       |JOIN $right
       |ON ${nestedJoin.condition(buildAlias, streamAlias)}
       |""".stripMargin
  }

  private def query(
      buildRelation: String,
      streamTable: String,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide,
      parentJoin: ParentJoin): String = {
    s"""
       |SELECT /*+ ${parentJoin.hint} */ nested.i, nested.v, other.v AS other_v
       |FROM (
       |  ${nestedQuery(buildRelation, streamTable, nestedJoin, buildSide)}
       |) nested
       |${parentJoin.joinClause} $other8 other
       |ON nested.i = other.i
       |""".stripMargin
  }

  private def validateCpuParentJoin(
      cpuPlan: SparkPlan,
      parentJoin: ParentJoin,
      expectedParentJoinCount: Int = 1): Unit = {
    val planHelper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
    parentJoin match {
      case SortMerge =>
        val smjs = planHelper.collect(cpuPlan) { case join: SortMergeJoinExec => join }
        assert(smjs.size == expectedParentJoinCount,
          s"Expected $expectedParentJoinCount CPU SortMergeJoinExec(s):\n$cpuPlan")
      case ShuffledHashBuildRight =>
        val shjs = planHelper.collect(cpuPlan) { case join: ShuffledHashJoinExec => join }
        assert(shjs.size == 1 && shjs.head.buildSide == BuildRight,
          s"Expected one CPU ShuffledHashJoinExec with BuildRight:\n$cpuPlan")
      case ShuffledHashBuildLeft =>
        val shjs = planHelper.collect(cpuPlan) { case join: ShuffledHashJoinExec => join }
        assert(shjs.size == 1 && shjs.head.buildSide == BuildLeft,
          s"Expected one CPU ShuffledHashJoinExec with BuildLeft:\n$cpuPlan")
    }
  }

  private def validateGpuPlan(
      plan: SparkPlan,
      expectedScans: Map[String, Option[Int]],
      expectNoShuffle: Boolean,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide,
      parentJoin: ParentJoin,
      expectedShuffledJoinCount: Int = 1): Unit = {
    val planHelper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
    val gpuScans = planHelper.collect(plan) {
      case scan: GpuFileSourceScanExec => scan
    }
    assert(gpuScans.size == expectedScans.size,
      s"Expected ${expectedScans.size} GPU scans, found ${gpuScans.size}:\n$plan")
    val scansByTable = gpuScans.map { scan =>
      val table = scan.tableIdentifier.map(_.table).getOrElse {
        fail(s"Expected a table identifier for GPU scan:\n$plan")
      }
      table -> scan.optionalNumCoalescedBuckets
    }.toMap
    assert(scansByTable == expectedScans,
      s"Unexpected GPU coalesced-bucket metadata:\n$plan")

    val cpuScans = planHelper.collect(plan) {
      case scan: FileSourceScanExec => scan
    }
    assert(cpuScans.isEmpty, s"Expected every file scan on GPU:\n$plan")

    val shuffledJoins = planHelper.collect(plan) {
      case join: GpuShuffledHashJoinExec => join
      case join: GpuShuffledAsymmetricHashJoinExec => join
      case join: GpuShuffledSymmetricHashJoinExec => join
    }
    assert(shuffledJoins.size == expectedShuffledJoinCount,
      s"Expected $expectedShuffledJoinCount GPU shuffled join(s):\n$plan")

    // Sized joins (GpuShuffledAsymmetricHashJoinExec / GpuShuffledSymmetricHashJoinExec)
    // select their build side dynamically at runtime and do not expose a static buildSide.
    // Assert buildSide on the outer parent join whenever GPU conversion emits
    // GpuShuffledHashJoinExec.
    (parentJoin, shuffledJoins.head) match {
      case (ShuffledHashBuildRight, join: GpuShuffledHashJoinExec) =>
        assert(join.buildSide == GpuBuildRight,
          s"Expected GPU parent join with GpuBuildRight:\n$plan")
      case (ShuffledHashBuildLeft, join: GpuShuffledHashJoinExec) =>
        assert(join.buildSide == GpuBuildLeft,
          s"Expected GPU parent join with GpuBuildLeft:\n$plan")
      case _ =>
    }

    val nestedBuildSides = nestedJoin match {
      case BroadcastHash =>
        planHelper.collect(plan) { case join: GpuBroadcastHashJoinExec => join.buildSide }
      case BroadcastNestedLoop =>
        planHelper.collect(plan) {
          case join: GpuBroadcastNestedLoopJoinExec => join.gpuBuildSide
        }
    }
    assert(nestedBuildSides == Seq(buildSide.expectedGpuBuildSide),
      s"Expected one GPU nested ${nestedJoin.name} with ${buildSide.expectedGpuBuildSide}, " +
        s"found $nestedBuildSides:\n$plan")

    val shuffles = planHelper.collect(plan) {
      case shuffle: ShuffleExchangeLike => shuffle
    }
    if (expectNoShuffle) {
      assert(shuffles.isEmpty, s"Bucket coalescing should eliminate shuffles:\n$plan")
    } else {
      assert(shuffles.nonEmpty,
        s"Expected at least one shuffle when bucket coalescing is not applied:\n$plan")
    }
  }

  private def runCase(
      scenario: Scenario,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide,
      parentJoin: ParentJoin,
      aqeEnabled: Boolean): Unit = {
    val sqlText = query(
      scenario.buildTable, scenario.streamTable, nestedJoin, buildSide, parentJoin)
    val conf = testConf(
      aqeEnabled, scenario.coalesceEnabled, scenario.maxBucketRatio)
    val (expected, cpuPlan) = withCpuSparkSession({ spark =>
      val df = spark.sql(sqlText)
      (df.collect(), df.queryExecution.executedPlan)
    }, conf)
    val (actual, gpuPlan) = withGpuSparkSession({ spark =>
      val df = spark.sql(sqlText)
      (df.collect(), df.queryExecution.executedPlan)
    }, conf)

    val expectedScans = Map(
      scenario.buildTable -> None,
      scenario.streamTable -> scenario.expectedStreamBuckets,
      other8 -> None)

    withClue(
      s"${scenario.name}, ${nestedJoin.name}, ${buildSide.name}, " +
        s"${parentJoin.name}, aqe=$aqeEnabled: ") {
      compareResults(sort = true, floatEpsilon = 0.0, expected, actual)
      assert(actual.length == 1 && !actual.head.isNullAt(2),
        s"Matching row was lost or null-padded:\n$gpuPlan")
      validateCpuParentJoin(cpuPlan, parentJoin)
      validateGpuPlan(
        gpuPlan, expectedScans, scenario.expectNoShuffle, nestedJoin, buildSide, parentJoin)
    }
  }

  test("SPARK-60382: nested broadcast joins coalesce only the streamed GPU scan") {
    val valid = Scenario("valid-16-to-8", build100, stream16,
      coalesceEnabled = true, maxBucketRatio = 4,
      expectedStreamBuckets = Some(8), expectNoShuffle = true)
    val shjBuildLeft = Scenario("shj-build-left-no-coalesce", build100, stream16,
      coalesceEnabled = true, maxBucketRatio = 4,
      expectedStreamBuckets = None, expectNoShuffle = false)
    val corrupting = Scenario("non-divisible-100-to-8", build16, stream100,
      coalesceEnabled = true, maxBucketRatio = 16,
      expectedStreamBuckets = None, expectNoShuffle = false)

    for {
      aqeEnabled <- Seq(false, true)
      parentJoin <- Seq(SortMerge, ShuffledHashBuildRight)
      nestedJoin <- Seq(BroadcastHash, BroadcastNestedLoop)
      buildSide <- Seq(NestedBuildLeft, NestedBuildRight)
    } {
      runCase(valid, nestedJoin, buildSide, parentJoin, aqeEnabled)
    }

    for {
      aqeEnabled <- Seq(false, true)
      nestedJoin <- Seq(BroadcastHash, BroadcastNestedLoop)
      buildSide <- Seq(NestedBuildLeft, NestedBuildRight)
    } {
      runCase(shjBuildLeft, nestedJoin, buildSide, ShuffledHashBuildLeft, aqeEnabled)
    }

    for {
      aqeEnabled <- Seq(false, true)
      parentJoin <- Seq(SortMerge, ShuffledHashBuildRight)
      nestedJoin <- Seq(BroadcastHash, BroadcastNestedLoop)
    } {
      runCase(corrupting, nestedJoin, NestedBuildLeft, parentJoin, aqeEnabled)
    }
  }

  test("SPARK-60382: outer bucket coalescing does not stamp inner bucketed join in build side") {
    val innerBucketedJoin =
      s"""(
         |  SELECT /*+ MERGE(b1, b2) */ b1.i, b1.k, b1.v
         |  FROM $inner100a b1
         |  JOIN $inner100b b2
         |  ON b1.i = b2.i
         |)""".stripMargin
    val expectedScans = Map(
      inner100a -> None,
      inner100b -> None,
      stream16 -> Some(8),
      other8 -> None)

    for {
      aqeEnabled <- Seq(false, true)
      parentJoin <- Seq(SortMerge, ShuffledHashBuildRight)
      nestedJoin <- Seq(BroadcastHash, BroadcastNestedLoop)
      buildSide <- Seq(NestedBuildLeft, NestedBuildRight)
    } {
      val sqlText = query(innerBucketedJoin, stream16, nestedJoin, buildSide, parentJoin)
      val conf = testConf(aqeEnabled, coalesceEnabled = true, maxBucketRatio = 4)
      val (expected, cpuPlan) = withCpuSparkSession({ spark =>
        val df = spark.sql(sqlText)
        (df.collect(), df.queryExecution.executedPlan)
      }, conf)
      val (actual, gpuPlan) = withGpuSparkSession({ spark =>
        val df = spark.sql(sqlText)
        (df.collect(), df.queryExecution.executedPlan)
      }, conf)

      withClue(
        s"inner-bucketed-build, ${nestedJoin.name}, ${buildSide.name}, " +
          s"${parentJoin.name}, aqe=$aqeEnabled: ") {
        compareResults(sort = true, floatEpsilon = 0.0, expected, actual)
        assert(actual.length == 1 && !actual.head.isNullAt(2),
          s"Matching row was lost or null-padded:\n$gpuPlan")
        val expectedCpuSmjCount = if (parentJoin == SortMerge) 2 else 1
        validateCpuParentJoin(cpuPlan, parentJoin, expectedCpuSmjCount)
        validateGpuPlan(
          gpuPlan,
          expectedScans,
          expectNoShuffle = true,
          nestedJoin = nestedJoin,
          buildSide = buildSide,
          parentJoin = parentJoin,
          expectedShuffledJoinCount = 2)
      }
    }
  }

  test("bucket coalescing enforces enabled, divisibility, and maxBucketRatio boundary") {
    val scenarios = Seq(
      Scenario("disabled", build100, stream16,
        coalesceEnabled = false, maxBucketRatio = 4,
        expectedStreamBuckets = None, expectNoShuffle = false),
      Scenario("non-divisible", build100, stream12,
        coalesceEnabled = true, maxBucketRatio = 4,
        expectedStreamBuckets = None, expectNoShuffle = false),
      Scenario("ratio-equal-boundary", build100, stream16,
        coalesceEnabled = true, maxBucketRatio = 2,
        expectedStreamBuckets = Some(8), expectNoShuffle = true),
      Scenario("ratio-just-exceeded", build100, stream16,
        coalesceEnabled = true, maxBucketRatio = 1,
        expectedStreamBuckets = None, expectNoShuffle = false),
      Scenario("ratio-exceeded", build100, stream64,
        coalesceEnabled = true, maxBucketRatio = 4,
        expectedStreamBuckets = None, expectNoShuffle = false))

    for {
      aqeEnabled <- Seq(false, true)
      scenario <- scenarios
      parentJoin <- Seq(SortMerge, ShuffledHashBuildRight)
    } {
      runCase(scenario, BroadcastHash, NestedBuildLeft, parentJoin, aqeEnabled)
    }
  }
}
