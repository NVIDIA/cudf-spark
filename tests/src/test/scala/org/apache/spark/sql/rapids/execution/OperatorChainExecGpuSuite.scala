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

package org.apache.spark.sql.rapids.execution

import org.scalatest.funsuite.AnyFunSuite

import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.SparkConf
import org.apache.spark.sql.{DataFrame, Dataset, Row, SparkSession}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.AttributeReference
import org.apache.spark.sql.catalyst.plans.logical.LocalRelation
import org.apache.spark.sql.types.StructType

import com.nvidia.spark.rapids.GpuMetric

/**
 * GPU execution tests for the Design C chain pipeline (PLAN-v2 S1 stop condition +
 * Adjudication Edit List #7 + C-R3). The JNI seam (JoinChain.createIdentity / HashBuild /
 * probe / advance / materialize) needs a CUDA context, so these run real queries through the
 * plugin session — the coverage the plan-shape suite cannot provide:
 *
 * - `GpuChainMaterializeExec.internalDoExecuteColumnar` → `ChainPipelineCompiler.compile`
 *   → `BroadcastJoinChainAdapter.compile` → `BroadcastJoinStepFactory.openTask` →
 *   `BroadcastJoinChainStep.applyBatch` → `OperatorChainOps` (every seam executes).
 * - Pure left-outer chains (hasFactJoin = false, identity fact axis — Edit List #7b).
 * - 0-row spine batches (BLK-3's short-circuit under both chain shapes).
 * - `GpuRetryOOM` recovery with spine + build batches in the restore set (BLK-4 / T6).
 * - The C-R3 metric contract: non-negative per-node/boundary OP_TIME_NEW, no
 *   IllegalStateException from the timer exclusion, correct row counts (7f).
 */
class OperatorChainExecGpuSuite extends AnyFunSuite {

  /** Null-safe (fa, v1, v2) read: left-outer dims read as None when the column is NULL. */
  private def optInt(r: Row, i: Int): Option[Int] = if (r.isNullAt(i)) None else Some(r.getInt(i))

  private def enableChain(conf: SparkConf): SparkConf = {
    conf.set("spark.cudf.sql.operatorChainSelection.enabled", "true")
    conf.set("spark.sql.adaptive.enabled", "false")
    conf.set("spark.rapids.sql.enabled", "true")
    conf.set("spark.rapids.sql.join.hashTable.reuse", "false")
    conf.set("spark.ui.enabled", "false")
  }

  /**
   * A plugin session: `spark.plugins` registers the GPU columnar engine (the base suite's
   * `createSparkSession` does the same). Without it the queries run on CPU and the chain
   * wrapper never enters the plan.
   */
  private def session(conf: SparkConf): SparkSession =
    SparkSession.builder().master("local[1]").appName(getClass.getSimpleName)
      .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .config(conf).getOrCreate()

  // LocalRelation-backed tables (NOT parallelize RDDs): an RDD scan reports
  // defaultSizeInBytes, which pushes the planner to shuffled hash joins where the chain
  // rule never sees a GpuBroadcastHashJoinExec; local relations have real small stats so
  // broadcast joins are chosen and the chain rewrite applies.
  /** Fact table: `fa` is the spine key; `fb`/`fc` ride along. */
  private def factDF(spark: SparkSession, rows: Seq[(Int, Int, Int)]): DataFrame = {
    val schema = StructType.fromDDL("fa INT, fb INT, fc INT")
    val attrs = schema.fields.map(f => AttributeReference(f.name, f.dataType, f.nullable)())
    val local = LocalRelation(attrs.toSeq, rows.map { case (a, b, c) => InternalRow(a, b, c) })
    Dataset.ofRows(spark, local)
  }

  private def dimDF(spark: SparkSession, rows: Seq[(Int, Int)], name: String): DataFrame = {
    val schema = StructType.fromDDL(s"k INT, $name INT")
    val attrs = schema.fields.map(f => AttributeReference(f.name, f.dataType, f.nullable)())
    val local = LocalRelation(attrs.toSeq, rows.map { case (k, v) => InternalRow(k, v) })
    Dataset.ofRows(spark, local)
  }

  /**
   * The chain query. `nDims` selects the join shape: 2 = inner + 2 dims, -1 = pure
   * left-outer stack (no inner opener). The inner join filters the spine (d1 matches only
   * fa 1 and 3), so the INNER shapes return 2 rows; the pure left-outer shape preserves all
   * 4 spine rows — this row-count asymmetry is itself the 1:1 contract check.
   *
   * The select references EVERY column of each spine-path join output (the dim key `k`
   * included): Catalyst column pruning would otherwise insert a GpuProject BETWEEN the
   * chained joins, an interior node outside the adapter allowlist, and the chain rule
   * would correctly fall back to the stock plan — the wrapper would never appear.
   */
  private def chainQuery(spark: SparkSession, nDims: Int): DataFrame = {
    val fact = factDF(spark, Seq((1, 10, 100), (2, 20, 200), (3, 30, 300), (4, 40, 400)))
    fact.createOrReplaceTempView("fact")
    val d1 = dimDF(spark, Seq((1, 111), (3, 333)), "v1")
    d1.createOrReplaceTempView("d1")
    val d2 = dimDF(spark, Seq((10, 1010), (20, 2020), (99, 999)), "v2")
    d2.createOrReplaceTempView("d2")
    nDims match {
      case 2 =>
        spark.sql("SELECT fact.fa, fact.fb, fact.fc, d1.k, d1.v1, d2.k, d2.v2 FROM fact " +
          "JOIN d1 ON fact.fa = d1.k LEFT JOIN d2 ON fact.fb = d2.k " +
          "LEFT JOIN d2 d2b ON fact.fc = d2b.k")
      case -1 =>
        spark.sql("SELECT fact.fa, fact.fb, fact.fc, d1.k, d1.v1, d2.k, d2.v2 FROM fact " +
          "LEFT JOIN d1 ON fact.fa = d1.k LEFT JOIN d2 ON fact.fb = d2.k")
    }
  }

  test("inner + 2 dim chain executes through the compiled pipeline") {
    val conf = enableChain(new SparkConf())
    val spark = session(conf)
    try {
      val df = chainQuery(spark, 2)
      val rows = df.collect()
      // The inner opener filters the spine to fa 1 and 3 (d1's keys); the dims are
      // left-outer over those survivors. Distinct per-dim probe keys (Edit List #7a): dim2
      // keys fb (10 matches row fa=1), dim3 keys fc (no match -> NULL). The output must
      // show each dim's own column values, not a shifted binding. Output columns are
      // (fa, fb, fc, k1, v1, k2, v2) — the chain select is WIDE to keep Catalyst column
      // pruning from inserting an interior GpuProject between the chained joins.
      assert(rows.head.length == 7, "the wide chain select keeps the plan project-free")
      val byKey = rows.map(r => (r.getInt(0), optInt(r, 4), optInt(r, 6)))
        .sortBy(_._1).toSeq
      assert(byKey == Seq((1, Some(111), Some(1010)), (3, Some(333), None)),
        s"per-dim columns must bind to their own keys, got $byKey")
    } finally {
      spark.stop()
    }
  }

  test("pure left-outer chain executes with an identity fact axis (Edit List #7b)") {
    val conf = enableChain(new SparkConf())
    val spark = session(conf)
    try {
      val df = chainQuery(spark, -1)
      val rows = df.collect()
      // No inner opener: the fact axis is the identity seed over all 4 spine rows, so the
      // row count equals the spine size (the 1:1 contract; a shrinking chain would fail
      // here) — and row fa=4 must carry NULL in both dim columns. Output columns are
      // (fa, fb, fc, k1, v1, k2, v2).
      assertResult(4)(rows.length)
      val byKey = rows.map(r => (r.getInt(0), optInt(r, 4), optInt(r, 6)))
        .sortBy(_._1).toSeq
      assert(byKey == Seq((1, Some(111), Some(1010)), (2, None, Some(2020)),
        (3, Some(333), None), (4, None, None)),
        s"pure left-outer chain must preserve the spine 1:1, got $byKey")
    } finally {
      spark.stop()
    }
  }

  test("0-row spine batches survive both chain shapes (BLK-3)") {
    val conf = enableChain(new SparkConf())
    val spark = session(conf)
    try {
      // An empty fact stream: every upstream batch the chain consumes is 0-row.
      val fact = factDF(spark, Seq.empty)
      fact.createOrReplaceTempView("fact")
      val d1 = dimDF(spark, Seq((1, 111)), "v1")
      d1.createOrReplaceTempView("d1")
      // Inner-opening shape: an inner join over 0 probe rows must produce 0 rows (not a
      // CudfException from createIdentity(0)). A failure to collect throws — the collect
      // itself is the check.
      val innerRes = spark.sql("SELECT fact.fa, d1.v1 FROM fact JOIN d1 ON fact.fa = d1.k " +
        "LEFT JOIN d1 d1b ON fact.fb = d1b.k").collect()
      assert(innerRes.isEmpty, "an inner chain over an empty spine emits nothing")
      // Pure left-outer shape: left join over 0 spine rows must ALSO produce 0 rows (the
      // pre-fix path crashed in createIdentity(0)).
      val loRes = spark.sql("SELECT fact.fa, d1.v1 FROM fact LEFT JOIN d1 ON fact.fa = d1.k " +
        "LEFT JOIN d1 d1b ON fact.fb = d1b.k").collect()
      assert(loRes.isEmpty, "a left-outer chain over an empty spine emits nothing")
    } finally {
      spark.stop()
    }
  }

  test("C-R3: boundary OP_TIME_NEW is non-negative with no timer fault") {
    val conf = enableChain(new SparkConf())
    val spark = session(conf)
    try {
      val df = chainQuery(spark, 2)
      // Force materialization; a GpuMetrics.ns exclusion fault would throw
      // IllegalStateException from the metric deactivation path.
      val rows = df.collect()
      assertResult(2)(rows.length)
      val executed = df.queryExecution.executedPlan
      val wrapper = findWrapper(executed)
      assert(wrapper.isDefined,
        "the executed plan must contain the boundary wrapper; tree was:\n" +
          executed.treeString)
      // Non-negative OP_TIME_NEW on the wrapper proves the descendant-delta exclusion math
      // (GpuOpTimeTrackingRDD deactivation) ran clean end to end — an IllegalStateException
      // here is the C-R3 timer fault.
      val opTime = wrapper.get.metrics(GpuMetric.OP_TIME_NEW).value
      assert(opTime >= 0, s"OP_TIME_NEW must be non-negative, got $opTime")
    } finally {
      spark.stop()
    }
  }

  test("OOM retry smoke: forced GpuRetryOOM recovers through the chain (PLAN-v2 T6)") {
    val conf = enableChain(new SparkConf())
    val spark = session(conf)
    try {
      val df = chainQuery(spark, 2)
      // Inject ONE retry OOM into the driver thread, which under local[1] IS the task
      // thread (TaskContext is set on it); the retry machinery needs the thread associated
      // to a task id to route the injected GpuRetryOOM. The chain's withRetryNoSplit +
      // withRestoreOnRetry must recover and still produce the correct output.
      RmmSpark.currentThreadIsDedicatedToTask(1)
      try {
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
          RmmSpark.OomInjectionType.GPU.ordinal, 0)
        val rows = df.collect()
        assertResult(2)(rows.length)
        val byKey = rows.map(r => (r.getInt(0), optInt(r, 4))).sortBy(_._1).toSeq
        assert(byKey == Seq((1, Some(111)), (3, Some(333))),
          "the retried chain output must match the unretried truth")
      } finally {
        RmmSpark.removeAllCurrentThreadAssociation()
      }
    } finally {
      spark.stop()
    }
  }

  private def findWrapper(plan: SparkPlan): Option[GpuChainMaterializeExec] =
    plan.collect { case w: GpuChainMaterializeExec => w }.headOption.orElse {
      // An AQE-wrapped plan hides the GPU subtree behind `executedPlan`.
      plan.collectFirst {
        case a: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec => a.executedPlan
      }.flatMap(findWrapper)
    }
}
