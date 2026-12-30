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
import com.nvidia.spark.rapids.window.GpuRowNumber

import org.apache.spark.SparkConf
import org.apache.spark.sql.catalyst.expressions.{Ascending, Descending, Rand, RowNumber, SortOrder}
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.execution.{RangeExec, SortExec}
import org.apache.spark.sql.execution.window.{Final, Partial, WindowGroupLimitExec}

class GpuWindowGroupLimitSuite extends SparkQueryCompareTestSuite {
  test("Partial planning keeps Spark's limit and tags only a replaceable matching local sort") {
    val range = Range(0L, 8L, 1L, Some(2))
    val child = RangeExec(range)
    child.setLogicalLink(range)
    val order = Seq(SortOrder(child.output.head, Ascending))
    val partial = WindowGroupLimitExec(Nil, order, RowNumber(), 7, Partial, child)
    def tagged(
        plan: WindowGroupLimitExec,
        settings: Map[String, String] = Map.empty): SparkPlanMeta[WindowGroupLimitExec] = {
      val meta = GpuOverrides.wrapPlan(plan, new RapidsConf(settings), None)
      meta.tagForGpu()
      meta
    }
    val local = SortExec(order, global = false, child)
    val small = tagged(partial.copy(limit = 8, child = local))
    assert(small.childPlans.head.shouldThisBeRemoved)
    val gpu = small.convertIfNeeded().asInstanceOf[GpuWindowGroupLimitExec]
    assert(gpu.child.isInstanceOf[GpuRangeExec])
    assert(gpu.partialSorter.isEmpty)
    assert(!tagged(partial.copy(partitionSpec = Seq(Rand(1L)))).shouldThisBeRemoved)
    assert(!tagged(partial.copy(orderSpec = Seq(SortOrder(Rand(1L), Ascending))))
      .shouldThisBeRemoved)
    val finalLimit = tagged(partial.copy(mode = Final, child = local))
    assert(!finalLimit.shouldThisBeRemoved && !finalLimit.childPlans.head.shouldThisBeRemoved)
    val globalSort = partial.copy(child = local.copy(global = true))
    assert(!tagged(globalSort).childPlans.head.shouldThisBeRemoved)
    val differentOrder = Seq(SortOrder(child.output.head, Descending))
    assert(!tagged(partial.copy(orderSpec = differentOrder, child = local))
      .childPlans.head.shouldThisBeRemoved)
    for (key <- Seq(small.confKey, small.childPlans.head.confKey)) {
      val fallback = tagged(partial.copy(child = local.copy()), Map(key -> "false"))
      assert(!fallback.childPlans.head.shouldThisBeRemoved)
    }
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
        assertResult(0L)(partial.metrics(GpuMetric.PARTIAL_PASS_THROUGH_BATCHES).value)
      }
    }
  }

  test("Partial pass-through counter tracks unreduced batches at DEBUG metrics level") {
    val sql = """SELECT * FROM (SELECT id, row_number() OVER
      | (PARTITION BY id % 4096 ORDER BY id DESC) AS r
      | FROM range(0, 8192, 1, 2)) WHERE r <= 1""".stripMargin
    val partial = checkParity(sql, enabled = true)
    assert(partial.metrics(GpuMetric.PARTIAL_PASS_THROUGH_BATCHES).value > 0L)
  }

  test("unsorted child below Partial WindowGroupLimit never runs unsorted groupBy scan") {
    val range = Range(0L, 8L, 1L, Some(2))
    val rangeExec = RangeExec(range)
    rangeExec.setLogicalLink(range)
    val idAttr = rangeExec.output.head
    val ordSpec = Seq(SortOrder(idAttr, Descending))
    val unsortedPartial = WindowGroupLimitExec(
      Nil, ordSpec, RowNumber(), 1, Partial, rangeExec)
    val unsortedFinal = unsortedPartial.copy(mode = Final)

    val disabledConf = new RapidsConf(
      Map(RapidsConf.ENABLE_PARTIAL_WINDOW_GROUP_LIMIT.key -> "false"))
    val disabledMeta = GpuOverrides.wrapPlan(unsortedPartial, disabledConf, None)
    disabledMeta.tagForGpu()
    assert(!disabledMeta.canThisBeReplaced)

    val finalMeta = GpuOverrides.wrapPlan(
      unsortedFinal, new RapidsConf(Map.empty[String, String]), None)
    finalMeta.tagForGpu()
    assert(!finalMeta.canThisBeReplaced)

    val enabledInput = WindowGroupLimitExec(
      Nil, ordSpec, RowNumber(), 1, Partial, RangeExec(range))
    enabledInput.child.setLogicalLink(range)
    val enabledMeta = GpuOverrides.wrapPlan(
      enabledInput, new RapidsConf(Map.empty[String, String]), None)
    enabledMeta.tagForGpu()
    assert(enabledMeta.canThisBeReplaced, enabledMeta.explain(all = true))
    val gpuEnabled = enabledMeta.convertIfNeeded().asInstanceOf[GpuWindowGroupLimitExec]
    assert(gpuEnabled.partialSorter.isDefined)

    val illegalDirect = GpuWindowGroupLimitExec(
      Seq(idAttr),
      Seq(SortOrder(idAttr, Descending)),
      GpuRowNumber,
      1,
      Partial,
      GpuRangeExec(0L, 4L, 1L, 2, range.output, 1024L))(
      Seq(SortOrder(idAttr, Ascending), SortOrder(idAttr, Descending)),
      optimizePartial = false)
    intercept[IllegalArgumentException] {
      illegalDirect.executeColumnar()
    }

    val sql = """SELECT k, v FROM (
      | SELECT k, v, row_number() OVER (PARTITION BY k ORDER BY v ASC) AS rn
      | FROM (
      |   SELECT id % 2 AS k,
      |     CASE WHEN id < 2 THEN (id + 1) * 100 ELSE id - 1 END AS v
      |   FROM range(0, 4, 1, 2)
      | )
      |) WHERE rn <= 1""".stripMargin

    for (enabled <- Seq(false, true)) {
      val conf = new SparkConf()
        .set("spark.sql.adaptive.enabled", "false")
        .set("spark.sql.codegen.wholeStage", "false")
        .set("spark.sql.shuffle.partitions", "2")
        .set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "4k")
        .set(RapidsConf.ENABLE_PARTIAL_WINDOW_GROUP_LIMIT.key, enabled.toString)
      if (!enabled) {
        conf.set(RapidsConf.TEST_ALLOWED_NONGPU.key, "WindowGroupLimitExec")
      }
      val cpuExecuted = withCpuSparkSession(_.sql(sql).queryExecution.executedPlan, conf)
      val withoutPartialSort = cpuExecuted.transformUp {
        case w: WindowGroupLimitExec if w.mode == Partial =>
          w.child match {
            case s: SortExec if !s.global => w.copy(child = s.child)
            case _ => w
          }
      }
      withGpuSparkSession({ spark =>
        val columnarRules = org.apache.spark.sql.execution.ApplyColumnarRulesAndInsertTransitions(
          spark.sessionState.columnarRules, false)
        val gpuPlan = columnarRules.apply(withoutPartialSort).transformUp {
          case r: GpuRangeExec => r.copy(targetSizeBytes = 16L)
        }
        val rows = gpuPlan.executeCollectPublic()
          .map(r => (r.getLong(0), r.getLong(1))).sortBy(_._1).toSeq
        assertResult(Seq((0L, 1L), (1L, 2L)))(rows)
        val gpuPartial = gpuPlan.collect {
          case g: GpuWindowGroupLimitExec if g.mode == Partial => g
        }
        assertResult(enabled)(gpuPartial.nonEmpty)
        if (enabled) {
          assert(gpuPartial.head.partialSorter.isDefined)
        }
      }, conf)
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
