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
package org.apache.spark.rdd

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, ObjectInputStream, ObjectOutputStream}

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Ascending, AttributeReference, NamedExpression,
  SortOrder}
import org.apache.spark.sql.execution.{SparkPlan, SubqueryExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuGreaterThan, GpuScalarSubquery, GpuWriteJobStatsTracker}
import org.apache.spark.sql.types.LongType
import org.apache.spark.util.SerializableConfiguration

class GpuColumnarRddSuite extends AnyFunSuite {
  private def check(op: GpuExec, allowed: Seq[SparkPlan] = Nil): Unit = {
    withClue(s"${op.nodeName}: ") {
      // Bypass executeQuery's SQL scope so an extra mapPartitions scope is visible.
      val rdd = op.doExecuteColumnar()
      assert(rdd.isInstanceOf[MapPartitionsRDD[_, _]])
      assert(rdd.scope.isEmpty)
      val bytes = new ByteArrayOutputStream()
      val stream = new ObjectOutputStream(bytes) {
        enableReplaceObject(true)
        override protected def replaceObject(obj: AnyRef): AnyRef = obj match {
          case plan: SparkPlan if !allowed.exists(_.exists(_ eq plan)) =>
            fail(s"Task closure captured ${plan.nodeName}")
          case _: SQLConf =>
            fail("Task closure captured SQLConf")
          case other => other
        }
      }
      withResource(stream)(_.writeObject(rdd))
      val deserialized = withResource(
        new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray)))(_.readObject())
      assert(deserialized.isInstanceOf[MapPartitionsRDD[_, _]])
    }
  }

  test("columnar RDDs do not capture the enclosing plan or add an operation scope") {
    SparkSession.clearActiveSession()
    SparkSession.clearDefaultSession()
    val spark = SparkSession.builder()
      .master("local[1]")
      .appName("GpuColumnarRddSuite")
      .config("spark.ui.enabled", "false")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .config(RapidsConf.OP_TIME_TRACKING_RDD_ENABLED.key, "false")
      .getOrCreate()
    try {
      val id = AttributeReference("id", LongType, nullable = false)()
      // An empty range has no upstream task closure of its own.
      val input = GpuRangeExec(0L, 0L, 1L, 1, Seq(id), 1024L)
      val order = Seq(SortOrder(id, Ascending))
      val projection = List(GpuAlias(id, "key")())
      val emptyProjection = GpuProjectExec(Nil, input)()
      val tracker = new GpuWriteJobStatsTracker(
        new SerializableConfiguration(spark.sessionState.newHadoopConf()),
        GpuWriteJobStatsTracker.basicMetrics,
        GpuWriteJobStatsTracker.taskMetrics)
      check(GpuProjectExec(projection, input)())
      check(GpuProjectExec(projection, input, enablePreSplit = false)())
      check(GpuFilterExec(GpuGreaterThan(id, GpuLiteral(0L)), input)())
      check(GpuCoalesceBatches(emptyProjection, RequireSingleBatch))
      check(GpuCoalesceBatches(emptyProjection, TargetSize(1024L)))
      check(GpuCoalesceBatches(input, TargetSize(1024L)))
      check(GpuCoalesceBatches(input, RequireSingleBatchWithFilter(GpuIsNotNull(id))))
      check(GpuCoalesceBatches(input, BatchedByKey(order)(order)))
      check(GpuShuffleCoalesceExec(input, 1024L))
      check(GpuSortExec(order, false, input, OutOfCoreSort)(order))
      check(GpuSortExec(order, false, input, OutOfCoreSort)(order, Some(Seq(tracker))))
      check(GpuSortExec(order, false, input, SortEachBatch)(order))
      check(GpuSortExec(order, false, input, FullSortSingleBatch)(order))
      check(GpuLocalLimitExec(3, input))
      check(GpuGlobalLimitExec(3, input, offset = 1))
      check(GpuTopN(3, order, projection, input, offset = 1)(order))
      check(GpuTopN(3, order, input.output, input)(order))

      // Only these expressions carry a subquery plan and its canonicalized form.
      val subquery = SubqueryExec("scalar", input.copy(end = 1L))
      val scalar = GpuScalarSubquery(subquery, NamedExpression.newExprId)
      val allowed = Seq(subquery, subquery.canonicalized)
      check(GpuProjectExec(List(GpuAlias(scalar, "value")()), input)(), allowed)
      check(GpuFilterExec(GpuGreaterThan(id, scalar), input)(), allowed)
      check(GpuTopN(3, order, List(GpuAlias(scalar, "value")()), input)(order), allowed)
    } finally {
      spark.stop()
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
    }
  }
}
