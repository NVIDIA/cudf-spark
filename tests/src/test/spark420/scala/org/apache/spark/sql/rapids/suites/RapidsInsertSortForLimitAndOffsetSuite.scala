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
{"spark":["420"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.{GpuGlobalLimitExec, GpuLocalLimitExec, GpuProjectExec,
  GpuSortExec, GpuTopN}
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.Dataset
import org.apache.spark.sql.IntegratedUDFTestUtils._
import org.apache.spark.sql.execution.CollectLimitExec
import org.apache.spark.sql.execution.GlobalLimitExec
import org.apache.spark.sql.execution.InsertSortForLimitAndOffsetSuite
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.TakeOrderedAndProjectExec
import org.apache.spark.sql.functions.{col, rand}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.utils.RapidsSQLTestsTrait
import org.apache.spark.sql.types.IntegerType

class RapidsInsertSortForLimitAndOffsetSuite
  extends InsertSortForLimitAndOffsetSuite with RapidsSQLTestsTrait {

  import testImplicits._

  private def assertHasGpuTopKSort(plan: SparkPlan): Unit = {
    assert(find(plan) {
      case _: GpuTopN => true
      case _ => false
    }.isDefined, s"Expected a GpuTopN in plan:\n$plan")
    assert(!exists(plan)(_.isInstanceOf[TakeOrderedAndProjectExec]),
      s"Unexpected TakeOrderedAndProjectExec in plan:\n$plan")
  }

  private def assertHasGpuCollectLimitExec(plan: SparkPlan): Unit = {
    assert(find(plan) {
      case _: GpuGlobalLimitExec => true
      case _ => false
    }.isDefined, s"Expected a GpuGlobalLimitExec in plan:\n$plan")
    assert(find(plan) {
      case _: GpuLocalLimitExec => true
      case _ => false
    }.isDefined, s"Expected a GpuLocalLimitExec in plan:\n$plan")
    assert(!exists(plan)(_.isInstanceOf[CollectLimitExec]),
      s"Unexpected CollectLimitExec in plan:\n$plan")
  }

  private def assertHasGpuGlobalLimitExec(plan: SparkPlan): Unit = {
    assert(find(plan) {
      case _: GpuGlobalLimitExec => true
      case _ => false
    }.isDefined, s"Expected a GpuGlobalLimitExec in plan:\n$plan")
    assert(!exists(plan)(_.isInstanceOf[GlobalLimitExec]),
      s"Unexpected GlobalLimitExec in plan:\n$plan")
  }

  // Mirrors the upstream hasLocalSort contract on the GPU plan shape:
  // GpuGlobalLimitExec -> GpuSortExec(!global) or
  // GpuGlobalLimitExec -> GpuProjectExec -> GpuSortExec(!global).
  private def hasLocalGpuSort(plan: SparkPlan): Boolean = {
    exists(plan) {
      case g: GpuGlobalLimitExec => hasLocalGpuSortBelow(g.child)
      case _ => false
    }
  }

  private def hasLocalGpuSortBelow(plan: SparkPlan): Boolean = plan match {
    case s: GpuSortExec => !s.global
    case p: GpuProjectExec => hasLocalGpuSortBelow(p.child)
    case _ => false
  }

  private def verifySortAddedGpu(df: Dataset[_]): Unit = {
    // Do distinct to trigger a shuffle, so that the LIMIT/OFFSET below won't be planned as
    // a plain global limit without the extra local sort.
    val shuffled = df.distinct()
    shuffled.collect()
    val physicalPlan = shuffled.queryExecution.executedPlan
    assertHasGpuGlobalLimitExec(physicalPlan)
    // Extra local sort is needed for middle LIMIT/OFFSET.
    assert(hasLocalGpuSort(physicalPlan),
      s"Expected a local GpuSortExec under GpuGlobalLimitExec in plan:\n$physicalPlan")
    // Make sure the schema does not change.
    assert(physicalPlan.schema == shuffled.schema)
  }

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      testName match {
        case "root LIMIT preserves data ordering with top-K sort" =>
          val df = spark.range(10).orderBy(col("id") % 8).limit(2)
          df.collect()
          val physicalPlan = df.queryExecution.executedPlan
          assertHasGpuTopKSort(physicalPlan)
          // Extra local sort is not needed for LIMIT with top-K sort optimization.
          assert(!hasLocalGpuSort(physicalPlan),
            s"Unexpected local GpuSortExec in plan:\n$physicalPlan")
        case "middle LIMIT preserves data ordering with top-K sort" =>
          val df = spark.range(10).orderBy(col("id") % 8).limit(2).distinct()
          df.collect()
          val physicalPlan = df.queryExecution.executedPlan
          assertHasGpuTopKSort(physicalPlan)
          // Extra local sort is not needed for LIMIT with top-K sort optimization.
          assert(!hasLocalGpuSort(physicalPlan),
            s"Unexpected local GpuSortExec in plan:\n$physicalPlan")
        case "root LIMIT preserves data ordering with CollectLimitExec" =>
          withSQLConf(SQLConf.TOP_K_SORT_FALLBACK_THRESHOLD.key -> "1") {
            val df = spark.range(10).orderBy(col("id") % 8).limit(2)
            df.collect()
            val physicalPlan = df.queryExecution.executedPlan
            assertHasGpuCollectLimitExec(physicalPlan)
            // Extra local sort is not needed for root LIMIT
            assert(!hasLocalGpuSort(physicalPlan),
              s"Unexpected local GpuSortExec in plan:\n$physicalPlan")
          }
        case "middle LIMIT preserves data ordering with the extra sort" =>
          withSQLConf(
            SQLConf.TOP_K_SORT_FALLBACK_THRESHOLD.key -> "1",
            // To trigger the bug, we have to disable the coalescing optimization.
            // Otherwise we use only one partition to read the range-partition shuffle
            // and there is only one shuffle block for the final single-partition
            // shuffle, random fetch order is no longer an issue.
            SQLConf.COALESCE_PARTITIONS_ENABLED.key -> "false") {
            val df = 1.to(10).map(v => v -> v).toDF("c1", "c2").orderBy(col("c1") % 8)
            verifySortAddedGpu(df.limit(2))
            verifySortAddedGpu(df.filter(col("c2") > rand()).limit(2))
            verifySortAddedGpu(df.select(col("c2")).limit(2))
            verifySortAddedGpu(df.filter(col("c2") > rand()).select(col("c2")).limit(2))

            if (sys.env.contains("SPARK_HOME") || sys.props.contains("spark.test.home")) {
              if (shouldTestPythonUDFs) {
                val pythonTestUDF = TestPythonUDF(name = "pyUDF", Some(IntegerType))
                verifySortAddedGpu(df.filter(pythonTestUDF(col("c2")) > rand()).limit(2))
                verifySortAddedGpu(df.select(pythonTestUDF(col("c2"))).limit(2))
              }
            }
          }
        case "root OFFSET preserves data ordering with CollectLimitExec" =>
          val df = spark.range(10).orderBy(col("id") % 8).offset(2)
          df.collect()
          val physicalPlan = df.queryExecution.executedPlan
          assertHasGpuCollectLimitExec(physicalPlan)
          // Extra local sort is not needed for root OFFSET
          assert(!hasLocalGpuSort(physicalPlan),
            s"Unexpected local GpuSortExec in plan:\n$physicalPlan")
        case "middle OFFSET preserves data ordering with the extra sort" =>
          val df = 1.to(10).map(v => v -> v).toDF("c1", "c2").orderBy(col("c1") % 8)
          verifySortAddedGpu(df.offset(2))
          verifySortAddedGpu(df.filter(col("c2") > rand()).offset(2))
          verifySortAddedGpu(df.select(col("c2")).offset(2))
          verifySortAddedGpu(df.filter(col("c2") > rand()).select(col("c2")).offset(2))

          if (sys.env.contains("SPARK_HOME") || sys.props.contains("spark.test.home")) {
            if (shouldTestPythonUDFs) {
              val pythonTestUDF = TestPythonUDF(name = "pyUDF", Some(IntegerType))
              verifySortAddedGpu(df.filter(pythonTestUDF(col("c2")) > rand()).offset(2))
              verifySortAddedGpu(df.select(pythonTestUDF(col("c2"))).offset(2))
            }
          }
        case _ => testFun
      }
    }
  }
}
