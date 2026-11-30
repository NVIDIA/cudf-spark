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

import java.util.concurrent.atomic.AtomicInteger

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.Attribute
import org.apache.spark.sql.catalyst.plans.physical.{IdentityBroadcastMode, SinglePartition}
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{LeafExecNode, SparkPlan}
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ENSURE_REQUIREMENTS,
  Exchange, REPARTITION_BY_NUM, ShuffleExchangeExec}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.GpuShuffleMetaBase

/**
 * Unit tests for `GpuOverrideUtil.tryOverride` and the top-level rule entry points
 * (`GpuQueryStagePrepOverrides.apply` and `GpuOverrides.apply`) to verify that `SparkPlan.clone()`
 * is skipped when `failOnError` is true and runs at most once when failure suppression is enabled,
 * and that a suppressed AQE query-stage prep failure keeps the query-stage tags.
 */
class GpuOverrideUtilSuite extends AnyFunSuite {

  private val mutationTag = TreeNodeTag[Boolean]("rapids.test.mutationTag")

  // Minimal leaf operator that counts `clone()` invocations (including recursive clones triggered
  // by parent plans such as `ShuffleExchangeExec`), preserves TreeNode tags across clones just
  // like Spark's `TreeNode.makeCopy`, and optionally throws during `output` inspection to simulate
  // a planning failure inside `GpuOverrides`.
  private case class CloneCountingLeaf(
      cloneCount: AtomicInteger,
      override val conf: SQLConf,
      failOnOutput: Boolean = false) extends LeafExecNode {
    override def output: Seq[Attribute] = {
      if (failOnOutput) {
        throw new IllegalStateException("simulated planning failure")
      }
      Seq.empty
    }

    override protected def doExecute(): RDD[InternalRow] =
      throw new UnsupportedOperationException("not executed")

    override def clone(): SparkPlan = {
      cloneCount.incrementAndGet()
      val copy = CloneCountingLeaf(cloneCount, conf, failOnOutput)
      copy.copyTagsFrom(this)
      copy
    }
  }

  private def newConf(testConf: Boolean, suppressFailure: Boolean): SQLConf = {
    val sqlConf = new SQLConf()
    sqlConf.setConfString(RapidsConf.SQL_ENABLED.key, "true")
    sqlConf.setConfString(RapidsConf.EXPLAIN.key, "NONE")
    sqlConf.setConfString(RapidsConf.TEST_CONF.key, testConf.toString)
    sqlConf.setConfString(RapidsConf.SUPPRESS_PLANNING_FAILURE.key, suppressFailure.toString)
    sqlConf
  }

  // `SparkPlan.conf` prefers the session that was active when the plan was constructed over
  // `SQLConf.withExistingConf`. Clear any active session, which an earlier suite on the same
  // thread may have left behind (even a stopped one), so the exchanges built here use `sqlConf`.
  private def withTestConf[T](sqlConf: SQLConf)(body: => T): T = {
    val previousSession = SparkSession.getActiveSession
    SparkSession.clearActiveSession()
    try {
      SQLConf.withExistingConf(sqlConf)(body)
    } finally {
      previousSession.foreach(SparkSession.setActiveSession)
    }
  }

  private val ensureRequirementsShuffle: SparkPlan => Exchange =
    child => ShuffleExchangeExec(SinglePartition, child, ENSURE_REQUIREMENTS)

  // Exchanges that AQE can turn into query stages. Only an ENSURE_REQUIREMENTS shuffle may be
  // exposed as a query-stage root without the `aqeQueryStageExchange` tag.
  private val stageRootExchanges: Seq[(String, SparkPlan => Exchange)] = Seq(
    "ENSURE_REQUIREMENTS shuffle" -> ensureRequirementsShuffle,
    "REPARTITION_BY_NUM shuffle" ->
        (child => ShuffleExchangeExec(SinglePartition, child, REPARTITION_BY_NUM)),
    "broadcast" -> (child => BroadcastExchangeExec(IdentityBroadcastMode, child)))

  private def newExchange(
      clones: AtomicInteger,
      sqlConf: SQLConf,
      failOnOutput: Boolean = false,
      exchangeOf: SparkPlan => Exchange = ensureRequirementsShuffle): Exchange = {
    val exchange = exchangeOf(CloneCountingLeaf(clones, sqlConf, failOnOutput))
    assert(exchange.conf eq sqlConf, "the exchange must read the test conf")
    exchange
  }

  // Purpose: Verify the default hot path (`TEST_CONF=false`, `SUPPRESS_PLANNING_FAILURE=false`).
  // When `failOnError` is true, `tryOverride` must avoid calling `plan.clone()` entirely and
  // return the exact result of `fn(plan)`.
  test("tryOverride skips plan.clone when failOnError is true") {
    val sqlConf = newConf(testConf = false, suppressFailure = false)
    val clones = new AtomicInteger(0)
    val leaf = CloneCountingLeaf(clones, sqlConf)
    val res = GpuOverrideUtil.tryOverride(identity)(leaf)
    assert(res eq leaf)
    assert(clones.get() == 0)
  }

  // Purpose: Verify that both ways of enabling `failOnError` — the default
  // (`SUPPRESS_PLANNING_FAILURE=false`) and test mode overriding suppression (`TEST_CONF=true`
  // with `SUPPRESS_PLANNING_FAILURE=true`) — skip `plan.clone()` and rethrow `NonFatal`
  // exceptions instead of swallowing them or returning an uninitialized fallback.
  test("tryOverride propagates NonFatal exceptions without cloning when failOnError is true") {
    val cases = Seq(
        newConf(testConf = false, suppressFailure = false),
        newConf(testConf = true, suppressFailure = true))
    cases.foreach { sqlConf =>
      val clones = new AtomicInteger(0)
      val leaf = CloneCountingLeaf(clones, sqlConf)
      val err = intercept[IllegalStateException] {
        GpuOverrideUtil.tryOverride { _ =>
          throw new IllegalStateException("simulated planning failure")
        }(leaf)
      }
      assert(err.getMessage == "simulated planning failure")
      assert(clones.get() == 0)
    }
  }

  // Purpose: Verify that when failure suppression is enabled (`TEST_CONF=false`,
  // `SUPPRESS_PLANNING_FAILURE=true`), `tryOverride` takes the backup clone *before* running
  // `fn(plan)`. If `fn` mutates TreeNode tags on the input plan and then throws `NonFatal`, the
  // returned fallback plan must be the clean pre-mutation clone without those leaked tags.
  test("tryOverride restores pre-mutation clone on NonFatal when suppressing failures") {
    val sqlConf = newConf(testConf = false, suppressFailure = true)
    val clones = new AtomicInteger(0)
    val leaf = CloneCountingLeaf(clones, sqlConf)
    val recovered = GpuOverrideUtil.tryOverride { p =>
      p.setTagValue(mutationTag, true)
      throw new IllegalStateException("simulated planning failure")
    }(leaf)
    assert(clones.get() == 1)
    assert(recovered ne leaf)
    assert(leaf.getTagValue(mutationTag).contains(true))
    assert(recovered.getTagValue(mutationTag).isEmpty)
  }

  // Purpose: Verify that fatal JVM errors (matching neither `NonFatal` nor fallback recovery)
  // are always rethrown even when `SUPPRESS_PLANNING_FAILURE=true` has created a fallback clone.
  test("tryOverride rethrows fatal errors even when suppressing failures") {
    val sqlConf = newConf(testConf = false, suppressFailure = true)
    val clones = new AtomicInteger(0)
    val leaf = CloneCountingLeaf(clones, sqlConf)
    val err = intercept[LinkageError] {
      GpuOverrideUtil.tryOverride { _ =>
        throw new LinkageError("simulated fatal error")
      }(leaf)
    }
    assert(err.getMessage == "simulated fatal error")
    assert(clones.get() == 1)
  }

  // Purpose: Exercise the real AQE query-stage prep entry point (`GpuQueryStagePrepOverrides`),
  // which delegates to `GpuOverrides.applyWithContext`. Confirm that:
  // 1) Under the default config (`SUPPRESS_PLANNING_FAILURE=false`), zero clones occur while AQE
  //    exchange tagging still runs normally.
  // 2) Under `SUPPRESS_PLANNING_FAILURE=true`, only the outermost `tryOverride` clones the plan
  //    (exactly 1 clone, not 2), proving `applyWithContext` has no nested `tryOverride`.
  test("GpuQueryStagePrepOverrides skips clone by default and clones once when suppressing") {
    val defaultConf = newConf(testConf = false, suppressFailure = false)
    withTestConf(defaultConf) {
      val clones = new AtomicInteger(0)
      val exchange = newExchange(clones, defaultConf)
      val res = GpuQueryStagePrepOverrides(null).apply(exchange)
      assert(res eq exchange)
      assert(clones.get() == 0)
      assert(res.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
    }

    val suppressConf = newConf(testConf = false, suppressFailure = true)
    withTestConf(suppressConf) {
      val clones = new AtomicInteger(0)
      val exchange = newExchange(clones, suppressConf)
      val res = GpuQueryStagePrepOverrides(null).apply(exchange)
      assert(res eq exchange)
      assert(clones.get() == 1)
      assert(res.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
    }
  }

  // Purpose: Verify failure recovery in `GpuQueryStagePrepOverrides.apply` when
  // `GpuOverrides.applyWithContext` throws, for every exchange kind AQE turns into a query stage:
  // 1) First run with `SUPPRESS_PLANNING_FAILURE=false` to prove the injected exception
  //    genuinely fires inside `GpuOverrides` (with 0 clones).
  // 2) Then run with `SUPPRESS_PLANNING_FAILURE=true` to prove the inner failure propagates to the
  //    outer `tryOverride` (not swallowed by a nested guard), producing exactly 1 clone. The
  //    fallback clone must keep the `aqeQueryStageExchange` tag, which marks query-stage roots
  //    rather than GPU decisions. Without it, a later GPU conversion of a broadcast or
  //    repartition stage cannot expose its exchange, and AQE rejects the stage.
  test("GpuQueryStagePrepOverrides fallback keeps query-stage tags on inner override failure") {
    stageRootExchanges.foreach { case (name, exchangeOf) =>
      val failFastConf = newConf(testConf = false, suppressFailure = false)
      withTestConf(failFastConf) {
        val clones = new AtomicInteger(0)
        val exchange = newExchange(clones, failFastConf, failOnOutput = true,
            exchangeOf = exchangeOf)
        val err = intercept[IllegalStateException] {
          GpuQueryStagePrepOverrides(null).apply(exchange)
        }
        assert(err.getMessage == "simulated planning failure", name)
        assert(clones.get() == 0, name)
      }

      val suppressConf = newConf(testConf = false, suppressFailure = true)
      withTestConf(suppressConf) {
        val clones = new AtomicInteger(0)
        val exchange = newExchange(clones, suppressConf, failOnOutput = true,
            exchangeOf = exchangeOf)
        val recovered = GpuQueryStagePrepOverrides(null).apply(exchange)
        assert(clones.get() == 1, name)
        assert(recovered ne exchange, name)
        assert(exchange.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true),
          name)
        assert(recovered.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true),
          name)
        assert(GpuTransitionOverrides.canExposeExchangeForAqeStage(recovered, None), name)
      }
    }
  }

  // Purpose: Verify that moving `tryOverride` from `applyWithContext` up to `GpuOverrides.apply`
  // preserves full guard coverage for direct `GpuOverrides` invocations:
  // 1) Under default config, `GpuOverrides.apply` performs 0 clones while still running GPU
  //    tagging (`gpuSupportedTag` is populated on the unsupported leaf).
  // 2) Under `SUPPRESS_PLANNING_FAILURE=true`, an override failure clones once and returns the
  //    clean untagged CPU `ShuffleExchangeExec` fallback plan rather than a converted or mutated
  //    plan.
  test("GpuOverrides skips clone by default and recovers cleanly when suppressing failures") {
    val defaultConf = newConf(testConf = false, suppressFailure = false)
    withTestConf(defaultConf) {
      val clones = new AtomicInteger(0)
      val exchange = newExchange(clones, defaultConf)
      GpuOverrides().apply(exchange)
      assert(clones.get() == 0)
      assert(exchange.child.getTagValue(RapidsMeta.gpuSupportedTag).nonEmpty)
    }

    val suppressConf = newConf(testConf = false, suppressFailure = true)
    withTestConf(suppressConf) {
      val clones = new AtomicInteger(0)
      val exchange = newExchange(clones, suppressConf, failOnOutput = true)
      val recovered = GpuOverrides().apply(exchange)
      assert(clones.get() == 1)
      assert(recovered ne exchange)
      assert(recovered.isInstanceOf[ShuffleExchangeExec])
      assert(recovered.asInstanceOf[ShuffleExchangeExec]
          .child.getTagValue(RapidsMeta.gpuSupportedTag).isEmpty)
    }
  }

  test("GpuQueryStagePrepOverrides skips plan conversion when driverless broadcast is disabled") {
    val conversions = new AtomicInteger(0)
    val listener: GpuOverridesListener = (_, _, _) => conversions.incrementAndGet()
    GpuOverrides.addListener(listener)
    try {
      val defaultConf = newConf(testConf = false, suppressFailure = false)
      withTestConf(defaultConf) {
        val exchange = newExchange(new AtomicInteger(0), defaultConf)
        val res = GpuQueryStagePrepOverrides(null).apply(exchange)
        assert(res eq exchange)
        assert(conversions.get() == 0)
        assert(exchange.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
        assert(exchange.getTagValue(RapidsMeta.gpuSupportedTag).exists(
          _.exists(_.contains("Columnar exchange without columnar children is inefficient"))))
        assert(exchange.child.getTagValue(RapidsMeta.gpuSupportedTag).nonEmpty)
        assert(exchange.getTagValue(GpuShuffleMetaBase.shuffleExOutputAttributes).nonEmpty)
        assert(exchange.getTagValue(GpuShuffleMetaBase.availableRuntimeDataTransition).nonEmpty)
      }

      val nonAqeDriverlessConf = newConf(testConf = false, suppressFailure = false)
      nonAqeDriverlessConf.setConfString(SQLConf.ADAPTIVE_EXECUTION_ENABLED.key, "false")
      nonAqeDriverlessConf.setConfString(RapidsConf.DRIVERLESS_BROADCAST_ENABLED.key, "true")
      withTestConf(nonAqeDriverlessConf) {
        val exchange = newExchange(new AtomicInteger(0), nonAqeDriverlessConf)
        val res = GpuQueryStagePrepOverrides(null).apply(exchange)
        assert(res eq exchange)
        assert(conversions.get() == 0)
        assert(exchange.child.getTagValue(RapidsMeta.gpuSupportedTag).nonEmpty)
        assert(exchange.getTagValue(GpuShuffleMetaBase.shuffleExOutputAttributes).nonEmpty)
      }

      val explainOnlyConf = newConf(testConf = false, suppressFailure = false)
      explainOnlyConf.setConfString(RapidsConf.SQL_MODE.key, "explainonly")
      withTestConf(explainOnlyConf) {
        val exchange = newExchange(new AtomicInteger(0), explainOnlyConf)
        val res = GpuQueryStagePrepOverrides(null).apply(exchange)
        assert(res eq exchange)
        assert(conversions.get() == 0)
        assert(exchange.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
        assert(exchange.child.getTagValue(RapidsMeta.gpuSupportedTag).nonEmpty)
        assert(exchange.getTagValue(GpuShuffleMetaBase.shuffleExOutputAttributes).nonEmpty)
      }

      val disabledConf = newConf(testConf = false, suppressFailure = false)
      disabledConf.setConfString(RapidsConf.SQL_ENABLED.key, "false")
      withTestConf(disabledConf) {
        val exchange = newExchange(new AtomicInteger(0), disabledConf)
        val res = GpuQueryStagePrepOverrides(null).apply(exchange)
        assert(res eq exchange)
        assert(conversions.get() == 0)
        assert(exchange.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
        assert(exchange.child.getTagValue(RapidsMeta.gpuSupportedTag).isEmpty)
        assert(exchange.getTagValue(GpuShuffleMetaBase.shuffleExOutputAttributes).isEmpty)
      }
    } finally {
      GpuOverrides.removeListener(listener)
    }
  }
}
