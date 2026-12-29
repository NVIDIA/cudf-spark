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
{"spark":["400","411","420"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.suites

import com.nvidia.spark.rapids.{GpuGlobalLimitExec, GpuLocalLimitExec, GpuProjectExec,
  GpuSortExec, GpuTopN}
import org.scalactic.source.Position
import org.scalatest.Tag

import org.apache.spark.sql.{DataFrame, Dataset}
import org.apache.spark.sql.IntegratedUDFTestUtils._
import org.apache.spark.sql.execution.InsertSortForLimitAndOffsetSuite
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.functions.{col, rand}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.utils.{RapidsSQLTestsTrait, SharedSuite, SuiteTestSettings}
import org.apache.spark.sql.types.IntegerType

class RapidsInsertSortForLimitAndOffsetSuite
    extends InsertSortForLimitAndOffsetSuite with RapidsSQLTestsTrait with SharedSuite {
  override protected def suiteSettings = RapidsInsertSortForLimitAndOffsetSuite

  import testImplicits._

  // The upstream plan helpers are private and match only Spark's CPU operators.
  // Strict validation checks fallback, but cannot tell when a required sort is missing.
  private def hasLocalGpuSort(plan: SparkPlan): Boolean = {
    find(plan) {
      case g: GpuGlobalLimitExec => g.child match {
        case s: GpuSortExec => !s.global
        case p: GpuProjectExec => p.child match {
          case s: GpuSortExec => !s.global
          case _ => false
        }
        case _ => false
      }
      case _ => false
    }.isDefined
  }

  private def verifyNoExtraSort(df: Dataset[_], topK: Boolean): Unit = {
    df.collect()
    val plan = df.queryExecution.executedPlan
    if (topK) {
      assert(find(plan)(_.isInstanceOf[GpuTopN]).isDefined, s"Missing GpuTopN:\n$plan")
    } else {
      // The GPU equivalent of CollectLimitExec has both global and local limits.
      assert(find(plan)(_.isInstanceOf[GpuGlobalLimitExec]).isDefined,
        s"Missing GpuGlobalLimitExec:\n$plan")
      assert(find(plan)(_.isInstanceOf[GpuLocalLimitExec]).isDefined,
        s"Missing GpuLocalLimitExec:\n$plan")
    }
    assert(!hasLocalGpuSort(plan), s"Unexpected local GpuSortExec:\n$plan")
  }

  private def verifySortAddedGpu(df: Dataset[_]): Unit = {
    // Do distinct to trigger a shuffle, so that the LIMIT/OFFSET below won't be planned as
    // a plain global limit without the extra local sort.
    val shuffled = df.distinct()
    shuffled.collect()
    val physicalPlan = shuffled.queryExecution.executedPlan
    // Extra local sort is needed for middle LIMIT/OFFSET.
    assert(hasLocalGpuSort(physicalPlan),
      s"Expected a local GpuSortExec under GpuGlobalLimitExec in plan:\n$physicalPlan")
    // Make sure the schema does not change.
    assert(physicalPlan.schema == shuffled.schema)
  }

  private def verifyMiddleQueries(limitOrOffset: DataFrame => DataFrame): Unit = {
    val df = 1.to(10).map(v => v -> v).toDF("c1", "c2").orderBy(col("c1") % 8)
    verifySortAddedGpu(limitOrOffset(df))
    verifySortAddedGpu(limitOrOffset(df.filter(col("c2") > rand(0L))))
    verifySortAddedGpu(limitOrOffset(df.select(col("c2"))))
    verifySortAddedGpu(limitOrOffset(df.filter(col("c2") > rand(0L)).select(col("c2"))))

    // Spark's Python availability probe itself requires a Spark home. Keep the four
    // non-Python checks active in Maven builds that provide only the Spark test JARs.
    if ((sys.env.contains("SPARK_HOME") || sys.props.contains("spark.test.home")) &&
        shouldTestPythonUDFs) {
      // Spark's TestPythonUDF uses the non-Arrow Python runner. Allow that fixture
      // only here. The local GPU sort and limit placement are still required (#17089).
      val key = "spark.rapids.sql.test.allowedNonGpu"
      withSQLConf(key -> s"${spark.conf.get(key)},BatchEvalPythonExec") {
        val pythonTestUDF = TestPythonUDF(name = "pyUDF", Some(IntegerType))
        verifySortAddedGpu(limitOrOffset(df.filter(pythonTestUDF(col("c2")) > rand(0L))))
        verifySortAddedGpu(limitOrOffset(df.select(pythonTestUDF(col("c2")))))
      }
    }
  }

  override protected def test(testName: String, testTags: Tag*)(testFun: => Any)(implicit
      pos: Position): Unit = {
    super.test(testName, testTags: _*) {
      def ordered = spark.range(10).orderBy(col("id") % 8)
      testName match {
        case "root LIMIT preserves data ordering with top-K sort" =>
          verifyNoExtraSort(ordered.limit(2), topK = true)
        case "middle LIMIT preserves data ordering with top-K sort" =>
          verifyNoExtraSort(ordered.limit(2).distinct(), topK = true)
        case "root LIMIT preserves data ordering with CollectLimitExec" =>
          withSQLConf(SQLConf.TOP_K_SORT_FALLBACK_THRESHOLD.key -> "1") {
            verifyNoExtraSort(ordered.limit(2), topK = false)
          }
        case "middle LIMIT preserves data ordering with the extra sort" =>
          // Coalescing would hide ordering issues by fetching just one shuffle block.
          withSQLConf(
            SQLConf.TOP_K_SORT_FALLBACK_THRESHOLD.key -> "1",
            SQLConf.COALESCE_PARTITIONS_ENABLED.key -> "false") {
            verifyMiddleQueries(_.limit(2))
          }
        case "root OFFSET preserves data ordering with CollectLimitExec" =>
          verifyNoExtraSort(ordered.offset(2), topK = false)
        case "middle OFFSET preserves data ordering with the extra sort" =>
          verifyMiddleQueries(_.offset(2))
        case _ => testFun
      }
    }
  }
}

object RapidsInsertSortForLimitAndOffsetSuite
    extends SuiteTestSettings[RapidsInsertSortForLimitAndOffsetSuite](strictGpuValidation = true)
