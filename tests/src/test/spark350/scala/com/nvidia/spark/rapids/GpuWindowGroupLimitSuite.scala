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
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids

import com.nvidia.spark.rapids.shims.GpuWindowGroupLimitExec

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.{Ascending, Rand, RowNumber, SortOrder}
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.execution.{RangeExec, SortExec}
import org.apache.spark.sql.execution.window.{Final, Partial, WindowGroupLimitExec}

class GpuWindowGroupLimitSuite extends SparkQueryCompareTestSuite {
  test("Partial planning skips small inputs and nondeterministic partition or order keys") {
    val conf = new RapidsConf(Map.empty[String, String])
    val range = Range(0L, 8L, 1L, Some(2))
    val child = RangeExec(range)
    child.setLogicalLink(range)
    val order = Seq(SortOrder(child.output.head, Ascending))
    val partial = WindowGroupLimitExec(Nil, order, RowNumber(), 7, Partial, child)
    def tagged(plan: WindowGroupLimitExec): SparkPlanMeta[WindowGroupLimitExec] = {
      val meta = GpuOverrides.wrapPlan(plan, conf, None)
      meta.tagForGpu()
      meta
    }
    val sorted = tagged(partial).convertIfNeeded().asInstanceOf[GpuWindowGroupLimitExec]
    assert(sorted.partialSorter.isEmpty)
    val local = SortExec(order, global = false, child)
    assert(tagged(partial.copy(limit = 8, child = local)).convertIfNeeded()
      .isInstanceOf[GpuRangeExec])
    assert(tagged(partial.copy(partitionSpec = Seq(Rand(1L)))).shouldThisBeRemoved)
    assert(tagged(partial.copy(orderSpec = Seq(SortOrder(Rand(1L), Ascending))))
      .shouldThisBeRemoved)
    assert(!tagged(partial.copy(limit = 8, mode = Final)).shouldThisBeRemoved)
    val global = partial.copy(child = SortExec(order, global = true, child))
    assert(tagged(global).convertIfNeeded().children.head.isInstanceOf[GpuSortExec])
  }

  private def checkParity(sql: String, enabled: Boolean): GpuWindowGroupLimitExec = {
    val conf = new SparkConf().set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.shuffle.partitions", "2")
      .set(RapidsConf.METRICS_LEVEL.key, "DEBUG")
      .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "4k")
      .set(RapidsConf.ENABLE_PARTIAL_WINDOW_GROUP_LIMIT.key, enabled.toString)
    val cpu = withCpuSparkSession(_.sql(sql).collect().sortBy(_.getLong(0)), conf)
    withGpuSparkSession({ spark =>
      // Keep the input at 64 rows per batch independently of the reduction budget.
      val plan = spark.sql(sql).queryExecution.executedPlan.transformUp {
        case r: GpuRangeExec => r.copy(targetSizeBytes = 512L)
      }
      assertResult(cpu.toSeq)(plan.executeCollectPublic().sortBy(_.getLong(0)).toSeq)
      val limits = plan.collect { case l: GpuWindowGroupLimitExec => l }
      val partial = limits.find(_.mode == Partial).getOrElse(fail(plan.toString))
      assert(partial.outputOrdering.isEmpty == enabled)
      assert((partial.requiredChildOrdering == Seq(Nil)) == enabled)
      assert(partial.child.find(_.isInstanceOf[GpuSortExec]).isEmpty == enabled)
      assert(!limits.exists(_.mode == Final))
      assert((partial.metrics(GpuMetric.SORT_TIME).value > 0) == enabled)
      partial
    }, conf)
  }

  private val functions = Seq("row_number", "rank", "dense_rank")
  for (fn <- functions; enabled <- Seq(true, false)) {
    test(s"GPU $fn matches CPU across batches, Partial optimization enabled=$enabled") {
      val key = if (fn == "row_number") "id" else "id DIV 8"
      val sql = s"""SELECT * FROM (SELECT id, $fn() OVER
        | (PARTITION BY id % 4 ORDER BY $key DESC NULLS LAST) AS r
        | FROM range(0, 8192, 1, 2)) WHERE r <= 2""".stripMargin
      val partial = checkParity(sql, enabled)
      if (enabled) {
        // Two partitions, four groups each, two rows per rank with the tied key.
        val rowsPerGroup = if (fn == "dense_rank") 4 else 2
        assertResult(8 * rowsPerGroup)(partial.metrics(GpuMetric.NUM_OUTPUT_ROWS).value)
      }
    }
  }

  for (fn <- functions; t <- Seq("FLOAT", "DOUBLE")) {
    test(s"GPU $fn matches CPU for mixed $t ordering across merges and budget flushes") {
      // Each pair of 64-row batches shares four groups. The late NULL wins;
      // (NaN, -0.0) and (NaN, +0.0) from different batches tie at K = 2.
      val tieBreaker = if (fn == "row_number") ", id DESC" else ""
      val sql = s"""WITH positions AS (
        | SELECT id, (id DIV 128) * 4 + id % 4 AS p, (id DIV 4) % 32 AS pos
        | FROM range(0, 8192, 1, 2)
        |), order_keys AS (
        | SELECT id, p, CASE WHEN pos = 17 THEN NULL WHEN pos % 16 < 3
        |   THEN CAST('NaN' AS $t) ELSE CAST(1 AS $t) END AS a,
        | CASE pos WHEN 0 THEN CAST('-0.0' AS $t) WHEN 1 THEN NULL
        |   ELSE CAST(pos % 16 AS $t) END AS b FROM positions
        |)
        |SELECT * FROM (SELECT id, $fn() OVER (PARTITION BY p
        | ORDER BY a DESC NULLS FIRST, b ASC NULLS LAST$tieBreaker) AS r FROM order_keys)
        |WHERE r <= 2""".stripMargin
      val partial = checkParity(sql, enabled = true)
      assert(partial.partialSorter.isDefined)
      val batches = partial.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value
      // Flush before the two partitions end, but not after every input batch.
      assert(batches > 2 && batches < partial.child.metrics(GpuMetric.NUM_OUTPUT_BATCHES).value)
      // Independent per-batch filtering would emit four candidates for each of 256 groups.
      assert(partial.metrics(GpuMetric.NUM_OUTPUT_ROWS).value < 256 * 4)
    }
  }
}
