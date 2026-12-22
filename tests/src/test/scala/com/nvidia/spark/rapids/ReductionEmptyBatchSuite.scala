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

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.ShimUnaryExecNode

import org.apache.spark.SparkConf
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{DataFrame, Row, SparkSession}
import org.apache.spark.sql.catalyst.{CatalystTypeConverters, InternalRow}
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.catalyst.expressions.aggregate.{AggregateMode, Complete, Final, Partial, PartialMerge}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Emits `emptyBefore` zero-row batches, then the child's batches unless `keepRows` is false,
 * then `emptyAfter` zero-row batches.
 */
case class EmptyBatchesExec(
    child: SparkPlan,
    emptyBefore: Int,
    keepRows: Boolean,
    emptyAfter: Int) extends ShimUnaryExecNode with GpuExec {
  override def output: Seq[Attribute] = child.output

  override protected def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException("columnar only")

  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val types = output.map(_.dataType).toArray
    val before = emptyBefore
    val keep = keepRows
    val after = emptyAfter
    child.executeColumnar().mapPartitions { iter =>
      val rows = if (keep) {
        iter
      } else {
        iter.foreach(cb => withResource(cb)(_ => ()))
        Iterator.empty
      }
      Iterator.fill(before)(GpuColumnVector.emptyBatchFromTypes(types)) ++ rows ++
        Iterator.fill(after)(GpuColumnVector.emptyBatchFromTypes(types))
    }
  }
}

/**
 * An aggregate with no grouping keys must return what Spark returns for the same rows when
 * zero-row batches reach it, in each aggregate mode.
 */
class ReductionEmptyBatchSuite extends SparkQueryCompareTestSuite {
  private val numRows = 8L

  private case class Input(name: String, emptyBefore: Int, keepRows: Boolean,
      emptyAfter: Int)

  private val inputs = Seq(
    Input("no input", 0, keepRows = false, 0),
    Input("only empty batches", 2, keepRows = false, 0),
    Input("an empty batch before rows", 1, keepRows = true, 0),
    Input("an empty batch after rows", 0, keepRows = true, 1))

  private case class Mode(name: String, slices: Int, withDistinct: Boolean,
      matches: Seq[AggregateMode] => Boolean)

  private val modes = Seq(
    Mode("Partial", 2, withDistinct = false, _.forall(_ == Partial)),
    Mode("Final", 2, withDistinct = false, _.forall(_ == Final)),
    // With one slice the plugin folds the partial and final aggregates into one Complete.
    Mode("Complete", 1, withDistinct = false, _.forall(_ == Complete)),
    // For a single distinct aggregate, Spark merges the other aggregates without keys.
    Mode("PartialMerge", 2, withDistinct = true, _.contains(PartialMerge)))

  // The aggregates whose first-pass row for an empty batch changes the result, and whether
  // to run them with ANSI on.
  private val aggs = Seq(
    "count(1)" -> false,
    "sum(d)" -> false,
    "sum(d)" -> true,
    "avg(d)" -> false,
    "avg(d)" -> true,
    "first(c)" -> false,
    "last(c)" -> false,
    "approx_count_distinct(id)" -> false)

  // c holds the same value in every row, so first and last do not depend on the order in
  // which Spark 4's shuffle returns the partitions.
  private def table(spark: SparkSession, rows: Long, slices: Int): DataFrame =
    spark.range(0, rows, 1, slices).selectExpr(
      "id", "cast(id % 3 as int) as g", "cast(id as decimal(12, 2)) as d", "id * 0 + 5 as c")

  private def gpuResult(spark: SparkSession, mode: Mode, exprs: Seq[String],
      input: Input): Array[Row] = {
    val df = table(spark, numRows, mode.slices).selectExpr(exprs: _*)
    val plan = df.queryExecution.executedPlan
    var replaced = 0
    val withInput = plan.transformUp {
      case agg: GpuHashAggregateExec if agg.groupingExpressions.isEmpty &&
          mode.matches(agg.aggregateExpressions.map(_.mode)) =>
        replaced += 1
        agg.withNewChildren(Seq(EmptyBatchesExec(agg.child, input.emptyBefore,
          input.keepRows, input.emptyAfter)))
    }
    assert(replaced == 1, s"expected one ${mode.name} aggregate without keys in\n$plan")
    val toRow = CatalystTypeConverters.createToScalaConverter(df.schema)
    withInput.executeCollect().map(r => toRow(r).asInstanceOf[Row])
  }

  for (mode <- modes; (agg, ansi) <- aggs) {
    val exprs = if (mode.withDistinct) Seq("count(DISTINCT g)", agg) else Seq(agg)
    test(s"${mode.name} $agg over empty batches${if (ansi) ", ANSI" else ""}") {
      if (agg.startsWith("approx_count_distinct")) {
        skipIfDatabricks("https://github.com/NVIDIA/cudf-spark/issues/12388")
      }
      val conf = new SparkConf()
        .set("spark.sql.shuffle.partitions", "2")
        .set("spark.sql.ansi.enabled", ansi.toString)
      val cpu = Seq(0L, numRows).map { rows =>
        rows -> withCpuSparkSession(
          s => table(s, rows, mode.slices).selectExpr(exprs: _*).collect(), conf)
      }.toMap
      inputs.foreach { input =>
        val gpu = withGpuSparkSession(s => gpuResult(s, mode, exprs, input), conf)
        withClue(s"${input.name}: ") {
          compareResults(sort = false, floatEpsilon = 0.0,
            cpu(if (input.keepRows) numRows else 0L), gpu)
        }
      }
    }
  }
}
