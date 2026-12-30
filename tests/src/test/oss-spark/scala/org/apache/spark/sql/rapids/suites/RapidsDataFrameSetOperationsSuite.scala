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

package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.{GpuUnionExec, ShimLoaderTemp}

import org.apache.spark.sql.{DataFrameSetOperationsSuite, Row}
import org.apache.spark.sql.catalyst.plans.physical.UnknownPartitioning
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuInMemoryTableScanExec
import org.apache.spark.sql.rapids.execution.GpuShuffleExchangeExecBase
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsBaseTrait, SharedSuite, SuiteTestSettings}

class RapidsDataFrameSetOperationsSuite
    extends DataFrameSetOperationsSuite with RapidsSQLTestsBaseTrait with SharedSuite {
  override protected def suiteSettings = RapidsDataFrameSetOperationsSuite

  import testImplicits._

  testRapids(
      "SPARK-37371: UnionExec should support columnar if all children support columnar") {
    val helper = ShimLoaderTemp.newAdaptiveSparkPlanHelperShim()
    def checkColumnar(plan: SparkPlan, expected: Int, matches: SparkPlan => Boolean): Unit = {
      val nodes = helper.collect(plan) { case p if matches(p) => p }
      assert(nodes.size == expected, s"Expected $expected matching GPU nodes in $plan")
      assert(nodes.forall(_.supportsColumnar), s"Expected columnar GPU nodes in $plan")
    }

    // The CPU cache flag does not affect the GPU cache reader's columnar contract.
    withGpuCacheScan {
      Seq(true, false).foreach { supported =>
        withSQLConf(SQLConf.CACHE_VECTORIZED_READER_ENABLED.key -> supported.toString) {
          val df1 = Seq(1, 2, 3).toDF("i").cache()
          val df2 = Seq(4, 5, 6).toDF("j").cache()
          df1.count()
          df2.count()

          val union = df1.union(df2)
          checkAnswer(union, Row(1) :: Row(2) :: Row(3) :: Row(4) :: Row(5) :: Row(6) :: Nil)
          val plan = union.queryExecution.executedPlan
          checkColumnar(plan, 2, _.isInstanceOf[GpuInMemoryTableScanExec])
          checkColumnar(plan, 1, _.isInstanceOf[GpuUnionExec])

          val mixedUnion = df1.union(Seq(7, 8, 9).toDF("k"))
          checkAnswer(mixedUnion, Row(1) :: Row(2) :: Row(3) :: Row(7) :: Row(8) :: Row(9) :: Nil)
          checkColumnar(mixedUnion.queryExecution.executedPlan, 1, _.isInstanceOf[GpuUnionExec])
        }
      }
    }
  }

  // Restrict replacements to inherited tests available in this Spark build.
  private def checkUnionPartitioning(name: String)(body: => Unit): Unit = {
    if (testNames.contains(name)) {
      testRapids(name)(body)
    }
  }

  private val unionOutputPartitioning = "spark.sql.unionOutputPartitioning"

  checkUnionPartitioning("SPARK-52921: union partitioning - reused shuffle") {
    withSQLConf(SQLConf.ADAPTIVE_EXECUTION_ENABLED.key -> "false") {
      val df1 = Seq((1, 2, 4), (1, 3, 5), (2, 2, 3), (2, 4, 5)).toDF("a", "b", "c")
      val df2 = Seq((1, 2, 4), (1, 3, 5), (2, 2, 3), (2, 4, 5)).toDF("a", "b", "c")

      val union = df1.repartition($"a").union(df2.repartition($"a"))
      val unionExec = union.queryExecution.executedPlan.collect {
        case u: GpuUnionExec => u
      }
      assert(unionExec.size == 1)

      val shuffle = df1.repartition($"a").queryExecution.executedPlan.collect {
        case s: GpuShuffleExchangeExecBase => s
      }
      assert(shuffle.size == 1)

      val reuseShuffle = union.queryExecution.executedPlan.collect {
        case r: ReusedExchangeExec => r
      }
      assert(reuseShuffle.size == 1)

      val childPartitioning = shuffle.head.outputPartitioning
      val partitioning = unionExec.head.outputPartitioning
      assert(partitioning == childPartitioning)
    }
  }

  checkUnionPartitioning("SPARK-52921: union partitioning - semantic equality") {
    val df1 = Seq((1, 2, 4), (1, 3, 5), (2, 2, 3), (2, 4, 5)).toDF("a", "b", "c")
    val df2 = Seq((4, 1, 5), (2, 4, 6), (1, 4, 2), (3, 5, 1)).toDF("d", "e", "f")

    var correctResult = Seq.empty[Row]
    withSQLConf(unionOutputPartitioning -> "false") {
      correctResult = df1.repartition($"a").union(df2.repartition($"d")).collect().toSeq
    }

    Seq(true, false).foreach { enabled =>
      withSQLConf(
          SQLConf.ADAPTIVE_EXECUTION_ENABLED.key -> "false",
          unionOutputPartitioning -> enabled.toString) {

        val union = df1.repartition($"a").union(df2.repartition($"d"))
        val unionExec = union.queryExecution.executedPlan.collect {
          case u: GpuUnionExec => u
        }
        assert(unionExec.size == 1)

        val shuffle = df1.repartition($"a").queryExecution.executedPlan.collect {
          case s: GpuShuffleExchangeExecBase => s
        }
        assert(shuffle.size == 1)

        val childPartitioning = shuffle.head.outputPartitioning
        val partitioning = unionExec.head.outputPartitioning
        if (enabled) {
          assert(partitioning == childPartitioning)
        }

        checkAnswer(union, correctResult)

        // Avoid unnecessary shuffle if union output partitioning is enabled
        val shuffledUnion = union.repartition($"a")
        val shuffleNumBefore = union.queryExecution.executedPlan.collect {
          case s: GpuShuffleExchangeExecBase => s
        }
        val shuffleNumAfter = shuffledUnion.queryExecution.executedPlan.collect {
          case s: GpuShuffleExchangeExecBase => s
        }

        if (enabled) {
          assert(shuffleNumBefore.size == shuffleNumAfter.size)
        } else {
          assert(shuffleNumBefore.size + 1 == shuffleNumAfter.size)
        }
        checkAnswer(union, shuffledUnion)
      }
    }
  }

  checkUnionPartitioning("SPARK-52921: union partitioning - range partitioning") {
    val df1 = Seq((1, 2, 4), (1, 3, 5), (2, 2, 3), (2, 4, 5)).toDF("a", "b", "c")
    val df2 = Seq((4, 1, 5), (2, 4, 6), (1, 4, 2), (3, 5, 1)).toDF("d", "e", "f")

    var correctResult = Seq.empty[Row]
    withSQLConf(unionOutputPartitioning -> "false") {
      correctResult = df1.repartitionByRange($"a")
        .union(df2.repartitionByRange($"d")).collect().toSeq
    }

    Seq(true, false).foreach { enabled =>
      withSQLConf(
        SQLConf.ADAPTIVE_EXECUTION_ENABLED.key -> "false",
        unionOutputPartitioning -> enabled.toString) {

        val union = df1.repartitionByRange($"a").union(df2.repartitionByRange($"d"))
        val unionExec = union.queryExecution.executedPlan.collect {
          case u: GpuUnionExec => u
        }
        assert(unionExec.size == 1)

        // For range partitioning, even children have the same partitioning,
        // the union output partitioning is still UnknownPartitioning.
        val partitioning = unionExec.head.outputPartitioning
        assert(partitioning.isInstanceOf[UnknownPartitioning])

        checkAnswer(union, correctResult)
      }
    }
  }
}

object RapidsDataFrameSetOperationsSuite
    extends SuiteTestSettings[RapidsDataFrameSetOperationsSuite](strictGpuValidation = false) {
  suite
    .exclude("SPARK-37371: UnionExec should support columnar if all children support columnar",
      ADJUST_UT(
        "CPU test uses CPU-specific node checks (InMemoryTableScanExec, UnionExec); GPU version " +
        "implemented as testRapids() in RapidsDataFrameSetOperationsSuite"))

  private val gpuPartitioning = ADJUST_UT(
    "Use GPU union and exchange nodes in the matching SPARK-52921 partitioning checks.")
  suite
    .exclude("SPARK-52921: union partitioning - reused shuffle", gpuPartitioning)
    .exclude("SPARK-52921: union partitioning - semantic equality", gpuPartitioning)
    .exclude("SPARK-52921: union partitioning - range partitioning", gpuPartitioning)
}
