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
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.{GpuShuffledAsymmetricHashJoinExec, GpuShuffledHashJoinExec,
  ShimLoaderTemp, SparkQueryCompareTestSuite}

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.FileSourceScanExec
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.{GpuBroadcastHashJoinExec,
  GpuBroadcastNestedLoopJoinExec}
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase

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
  }

  private case object BuildLeft extends NestedBuildSide {
    override val name: String = "build-left"
  }

  private case object BuildRight extends NestedBuildSide {
    override val name: String = "build-right"
  }

  private sealed trait ParentJoin {
    def name: String
    def hint: String
  }

  private case object SortMerge extends ParentJoin {
    override val name: String = "smj"
    override val hint: String = "MERGE(nested, other)"
  }

  private case object ShuffledHash extends ParentJoin {
    override val name: String = "shj"
    override val hint: String = "SHUFFLE_HASH(other)"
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
  private val stream12 = tablePrefix + "stream12"
  private val stream16 = tablePrefix + "stream16"
  private val stream64 = tablePrefix + "stream64"
  private val stream100 = tablePrefix + "stream100"
  private val other8 = tablePrefix + "other8"

  private val allTables =
    Seq(build16, build100, stream12, stream16, stream64, stream100, other8)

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
    writeBucketedTable(spark, stream12, 12, Seq((pickedKey, 1, "stream12")))
    writeBucketedTable(spark, stream16, 16, Seq((pickedKey, 1, "stream16")))
    writeBucketedTable(spark, stream64, 64, Seq((pickedKey, 1, "stream64")))
    writeBucketedTable(spark, stream100, 100, Seq((pickedKey, 1, "stream100")))
    writeBucketedTable(spark, other8, 8, Seq((pickedKey, 1, "other8")))
  }

  private def nestedQuery(
      scenario: Scenario,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide): String = {
    val (left, right, buildAlias, streamAlias) = buildSide match {
      case BuildLeft =>
        (s"${scenario.buildTable} build", s"${scenario.streamTable} stream",
          "build", "stream")
      case BuildRight =>
        (s"${scenario.streamTable} stream", s"${scenario.buildTable} build",
          "build", "stream")
    }
    s"""
       |SELECT /*+ BROADCAST(build) */ stream.i, stream.v
       |FROM $left
       |JOIN $right
       |ON ${nestedJoin.condition(buildAlias, streamAlias)}
       |""".stripMargin
  }

  private def query(
      scenario: Scenario,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide,
      parentJoin: ParentJoin): String = {
    s"""
       |SELECT /*+ ${parentJoin.hint} */ nested.i, nested.v, other.v AS other_v
       |FROM (
       |  ${nestedQuery(scenario, nestedJoin, buildSide)}
       |) nested
       |LEFT OUTER JOIN $other8 other
       |ON nested.i = other.i
       |""".stripMargin
  }

  private def validateGpuPlan(
      plan: org.apache.spark.sql.execution.SparkPlan,
      scenario: Scenario,
      nestedJoin: NestedJoin): Unit = {
    val planHelper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
    val gpuScans = planHelper.collect(plan) {
      case scan: GpuFileSourceScanExec => scan
    }
    val scansByTable = gpuScans.map { scan =>
      val table = scan.tableIdentifier.map(_.table).getOrElse {
        fail(s"Expected a table identifier for GPU scan:\n$plan")
      }
      table -> scan.optionalNumCoalescedBuckets
    }.toMap
    val expectedScans = Map(
      scenario.buildTable -> None,
      scenario.streamTable -> scenario.expectedStreamBuckets,
      other8 -> None)
    assert(scansByTable == expectedScans,
      s"Unexpected GPU coalesced-bucket metadata for ${scenario.name}:\n$plan")

    val cpuScans = planHelper.collect(plan) {
      case scan: FileSourceScanExec => scan
    }
    assert(cpuScans.isEmpty, s"Expected every file scan on GPU:\n$plan")

    val parentJoins = planHelper.collect(plan) {
      case join: GpuShuffledHashJoinExec => join
      case join: GpuShuffledAsymmetricHashJoinExec => join
    }
    assert(parentJoins.size == 1, s"Expected one GPU parent shuffled join:\n$plan")

    val nestedJoins = nestedJoin match {
      case BroadcastHash =>
        planHelper.collect(plan) { case join: GpuBroadcastHashJoinExec => join }
      case BroadcastNestedLoop =>
        planHelper.collect(plan) { case join: GpuBroadcastNestedLoopJoinExec => join }
    }
    assert(nestedJoins.size == 1, s"Expected one GPU nested ${nestedJoin.name}:\n$plan")

    if (scenario.expectNoShuffle) {
      val shuffles = planHelper.collect(plan) {
        case shuffle: GpuShuffleExchangeExecBase => shuffle
      }
      assert(shuffles.isEmpty, s"Bucket coalescing should eliminate parent shuffles:\n$plan")
    }
  }

  private def runCase(
      scenario: Scenario,
      nestedJoin: NestedJoin,
      buildSide: NestedBuildSide,
      parentJoin: ParentJoin,
      aqeEnabled: Boolean): Unit = {
    val sqlText = query(scenario, nestedJoin, buildSide, parentJoin)
    val conf = testConf(
      aqeEnabled, scenario.coalesceEnabled, scenario.maxBucketRatio)
    val expected = withCpuSparkSession(
      spark => spark.sql(sqlText).collect(),
      conf)
    val (actual, plan) = withGpuSparkSession({ spark =>
      val df = spark.sql(sqlText)
      val rows = df.collect()
      (rows, df.queryExecution.executedPlan)
    }, conf)

    withClue(
      s"${scenario.name}, ${nestedJoin.name}, ${buildSide.name}, " +
        s"${parentJoin.name}, aqe=$aqeEnabled: ") {
      compareResults(sort = true, floatEpsilon = 0.0, expected, actual)
      assert(actual.length == 1 && !actual.head.isNullAt(2),
        s"Matching row was lost or null-padded:\n$plan")
      validateGpuPlan(plan, scenario, nestedJoin)
    }
  }

  test("SPARK-60382: nested broadcast joins coalesce only the streamed GPU scan") {
    val valid = Scenario("valid-16-to-8", build100, stream16,
      coalesceEnabled = true, maxBucketRatio = 4,
      expectedStreamBuckets = Some(8), expectNoShuffle = true)
    val corrupting = Scenario("non-divisible-100-to-8", build16, stream100,
      coalesceEnabled = true, maxBucketRatio = 16,
      expectedStreamBuckets = None, expectNoShuffle = false)

    try {
      withCpuSparkSession(setupTables)

      for {
        aqeEnabled <- Seq(false, true)
        parentJoin <- Seq(SortMerge, ShuffledHash)
        nestedJoin <- Seq(BroadcastHash, BroadcastNestedLoop)
        buildSide <- Seq(BuildLeft, BuildRight)
      } {
        runCase(valid, nestedJoin, buildSide, parentJoin, aqeEnabled)
      }

      for {
        aqeEnabled <- Seq(false, true)
        parentJoin <- Seq(SortMerge, ShuffledHash)
        nestedJoin <- Seq(BroadcastHash, BroadcastNestedLoop)
      } {
        runCase(corrupting, nestedJoin, BuildLeft, parentJoin, aqeEnabled)
      }
    } finally {
      withCpuSparkSession { spark =>
        allTables.foreach(table => spark.sql(s"DROP TABLE IF EXISTS $table"))
      }
    }
  }

  test("bucket coalescing rejects disabled, non-divisible, and ratio-exceeded cases") {
    val scenarios = Seq(
      Scenario("disabled", build100, stream16,
        coalesceEnabled = false, maxBucketRatio = 4,
        expectedStreamBuckets = None, expectNoShuffle = false),
      Scenario("non-divisible", build100, stream12,
        coalesceEnabled = true, maxBucketRatio = 4,
        expectedStreamBuckets = None, expectNoShuffle = false),
      Scenario("ratio-exceeded", build100, stream64,
        coalesceEnabled = true, maxBucketRatio = 4,
        expectedStreamBuckets = None, expectNoShuffle = false))

    try {
      withCpuSparkSession(setupTables)
      for {
        scenario <- scenarios
        parentJoin <- Seq(SortMerge, ShuffledHash)
      } {
        runCase(scenario, BroadcastHash, BuildLeft, parentJoin, aqeEnabled = false)
      }
    } finally {
      withCpuSparkSession { spark =>
        allTables.foreach(table => spark.sql(s"DROP TABLE IF EXISTS $table"))
      }
    }
  }
}
