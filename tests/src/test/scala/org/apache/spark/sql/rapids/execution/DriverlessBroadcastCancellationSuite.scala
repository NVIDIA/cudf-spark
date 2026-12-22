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

import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}

import com.nvidia.spark.rapids.{DatabricksShimVersion, GpuCoalesceBatches, GpuCpuBridgeExpression, GpuMetric, GpuOverrides, GpuOverridesListener, GpuQueryStagePrepOverrides, GpuRangeExec, GpuSinglePartitioning, GpuTransitionOverrides, JustRowsColumnarBatch, RapidsConf, RowBasedShuffleChecksumConf, ShimLoader, ShuffleBufferCatalog, SpillableColumnarBatch, TargetSize}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.BroadcastExchangeShims
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.{SparkEnv, SparkException}
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{FileUtils, SparkSession}
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, Attribute, AttributeReference, BindReferences, Expression, ExprId, Literal}
import org.apache.spark.sql.catalyst.optimizer.BuildRight
import org.apache.spark.sql.catalyst.plans.Inner
import org.apache.spark.sql.catalyst.plans.logical.Range
import org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode
import org.apache.spark.sql.catalyst.trees.TreeNodeTag
import org.apache.spark.sql.execution.{DriverlessBroadcastPlanInfoTestSupport, ExecSubqueryExpression, InputAdapter, InSubqueryExec, LeafExecNode, ProjectExec, RangeExec, ReusedSubqueryExec, ScalarSubquery, SparkPlan, SubqueryAdaptiveBroadcastExec, SubqueryExec, UnionExec, WholeStageCodegenExec}
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec
import org.apache.spark.sql.execution.exchange.{BroadcastExchangeExec, ENSURE_REQUIREMENTS, ReusedExchangeExec}
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, HashedRelationBroadcastMode, HashJoin}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuScalarSubquery, GpuShuffleEnv}
import org.apache.spark.sql.types.LongType
import org.apache.spark.sql.vectorized.ColumnarBatch

object DriverlessBroadcastCancellationSuite {
  case class EmptyColumnarPlan(override val output: Seq[Attribute] = Seq.empty)
      extends LeafExecNode {
    override def supportsColumnar: Boolean = true
    override protected def doExecute(): RDD[InternalRow] = sparkContext.emptyRDD
    override protected def doExecuteColumnar(): RDD[ColumnarBatch] = sparkContext.emptyRDD
  }
}

class DriverlessBroadcastCancellationSuite extends AnyFunSuite with BeforeAndAfterAll {
  import DriverlessBroadcastCancellationSuite.EmptyColumnarPlan

  private var session: SparkSession = _

  private def isDatabricks: Boolean =
    ShimLoader.getShimVersion.isInstanceOf[DatabricksShimVersion]

  override def beforeAll(): Unit = {
    super.beforeAll()
    session = SparkSession.builder().master("local[2]")
      .appName(getClass.getSimpleName).config("spark.ui.enabled", "false")
      .config("spark.sql.adaptive.enabled", "false")
      .config("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .config("spark.rapids.shuffle.mode", "UCX")
      .config("spark.rapids.sql.join.hashTable.reuse", "false")
      .config(RowBasedShuffleChecksumConf.ChecksumEnabledKey, "false")
      .config(RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey, "false")
      .getOrCreate()
  }

  override def afterAll(): Unit = {
    try {
      if (session != null) session.stop()
    } finally {
      super.afterAll()
    }
  }

  private class ControlledExchange(
      childPlan: SparkPlan,
      cpu: BroadcastExchangeExec,
      initial: GpuBroadcastExchangeExecBase.BroadcastFuture[Broadcast[Any]],
      started: () => Unit = () => ())
      extends GpuBroadcastExchangeExec(IdentityBroadcastMode, childPlan)(cpu) {
    override protected lazy val materializationFuture = {
      started()
      initial
    }
  }

  test("reused codegen stages validate their permitted CPU leaves") {
    session.withActive {
      val cpu = session.range(4).queryExecution.executedPlan
      assert(cpu.isInstanceOf[WholeStageCodegenExec])
      val validator = new GpuTransitionOverrides(session)
      Seq(cpu, InputAdapter(cpu)).foreach { child =>
        val shuffle = GpuShuffleExchangeExec(GpuSinglePartitioning, child,
          ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
        val reused = ReusedExchangeExec(shuffle.output, shuffle)
        val enabled = Map("spark.rapids.sql.driverlessBroadcast.enabled" -> "true")
        val allowed = new RapidsConf(enabled ++
          Map("spark.rapids.sql.test.allowedNonGpu" -> "RangeExec"))
        validator.assertIsOnTheGpu(reused, allowed)
        val error = intercept[IllegalArgumentException] {
          validator.assertIsOnTheGpu(reused, new RapidsConf(enabled))
        }
        assert(error.getMessage.contains("RangeExec"))
        val disabledError = intercept[IllegalArgumentException] {
          validator.assertIsOnTheGpu(reused,
            new RapidsConf(Map("spark.rapids.sql.test.allowedNonGpu" -> "RangeExec")))
        }
        assert(disabledError.getMessage.contains("ReusedExchangeExec"))
      }
    }
  }

  test("broadcast exchanges register driverless metrics only with opt-in") {
    session.withActive {
      val key = "spark.rapids.sql.driverlessBroadcast.enabled"
      val previous = session.conf.getOption(key)
      val driverless = Set("driverlessBuildBytes", "fallbackBroadcastBytes",
        "driverlessStageTime", "driverlessStageFallbacks")
      try {
        val exchanges = Seq(false, true, false).map { enabled =>
          session.conf.set(key, enabled.toString)
          val child = EmptyColumnarPlan()
          val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
          val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
          enabled -> exchange
        }
        session.conf.set(key, "false")
        exchanges.foreach { case (enabled, exchange) =>
          val names = exchange.additionalMetrics.keySet
          assert(Set("dataSize", GpuMetric.COLLECT_TIME, GpuMetric.BUILD_TIME,
            "broadcastTime").subsetOf(names))
          assert(names.intersect(driverless) == (if (enabled) driverless else Set.empty))
        }
      } finally {
        previous match {
          case Some(value) => session.conf.set(key, value)
          case None => session.conf.unset(key)
        }
      }
    }
  }

  Seq(false, true).foreach { failCatalog =>
    test(s"shuffle unregister continues after cache disposal fails, catalog failure=$failCatalog") {
      session.withActive {
        val primary = new IllegalStateException("cache disposal failed")
        val secondary = new IllegalArgumentException("catalog cleanup failed")
        val references = new AtomicInteger(1)
        val cache = new ExecutorBroadcastCache[SpillableColumnarBatch](owned => {
          withResource(owned)(_ => ())
          references.decrementAndGet()
          throw primary
        })
        cache.getOrBuild[Unit](91, () => new JustRowsColumnarBatch(1),
          () => (), () => ())(_ => (), _ => ())
        val catalog = new ShuffleBufferCatalog {
          override def unregisterShuffle(id: Int): Unit = {
            super.unregisterShuffle(id)
            if (failCatalog) throw secondary
          }
        }
        catalog.registerShuffle(91)
        val conf = new RapidsConf(Map("spark.rapids.shuffle.mode" -> "UCX"))
        val testEnv = new GpuShuffleEnv(conf) {
          override protected def createBroadcastCache():
              ExecutorBroadcastCache[SpillableColumnarBatch] = cache
          override def getCatalog: ShuffleBufferCatalog = catalog
        }
        assert(testEnv.broadcastCache eq cache)
        try {
          val error = intercept[IllegalStateException] {
            testEnv.invalidateBroadcastAndThen(91) {
              catalog.unregisterShuffle(91)
            }
          }
          assert(error eq primary)
          assert(!catalog.hasActiveShuffle(91))
          assert(cache.activeEntryCount == 0 && references.get() == 0)
          assert(error.getSuppressed.contains(secondary) == failCatalog)
        } finally {
          cache.close()
        }
      }
    }
  }

  Seq(false, true).foreach { failTeardown =>
    test(s"cache disposal failure still runs remaining teardown, teardown failure=$failTeardown") {
      session.withActive {
        val primary = new IllegalStateException("cache close failed")
        val secondary = new IllegalArgumentException("remaining teardown failed")
        val references = new AtomicInteger(1)
        val cache = new ExecutorBroadcastCache[SpillableColumnarBatch](owned => {
          withResource(owned)(_ => ())
          references.decrementAndGet()
          throw primary
        })
        cache.getOrBuild[Unit](92, () => new JustRowsColumnarBatch(1),
          () => (), () => ())(_ => (), _ => ())
        val testEnv = new GpuShuffleEnv(new RapidsConf(Map.empty[String, String])) {
          override protected def createBroadcastCache():
              ExecutorBroadcastCache[SpillableColumnarBatch] = cache
        }
        assert(testEnv.broadcastCache eq cache)
        val service = Executors.newSingleThreadExecutor()
        try {
          val error = intercept[IllegalStateException] {
            testEnv.closeBroadcastCacheAndThen {
              service.shutdown()
              if (failTeardown) throw secondary
            }
          }
          assert(error eq primary)
          assert(service.isShutdown)
          assert(cache.activeEntryCount == 0 && references.get() == 0)
          assert(error.getSuppressed.contains(secondary) == failTeardown)
        } finally {
          service.shutdownNow()
          cache.close()
        }
      }
    }
  }

  test("pure GPU consumers can share a reused AQE build with distinct output attributes") {
    session.withActive {
      val key = AttributeReference("key", LongType)()
      val probe = EmptyColumnarPlan(Seq(key))
      val child = EmptyColumnarPlan(Seq(key.newInstance()))
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
      val stage = DriverlessBroadcastTestShim.stage(exchange, cpu.canonicalized)
      val reused = DriverlessBroadcastTestShim.reuse(stage, Seq(child.output.head.newInstance()))
      val first = DriverlessBroadcastTestShim.join(probe, stage)
      val second = DriverlessBroadcastTestShim.join(probe, reused)
      assert(stage.output.head.exprId != reused.output.head.exprId)
      assert(DriverlessBroadcastEligibility.sharedBuilds(
        UnionExec(Seq(first, second))).isEmpty)
    }
  }

  test("only scalar subqueries pass the Driverless expression check") {
    session.withActive {
      val child = DriverlessBroadcastTestShim.scan(Seq(AttributeReference("k", LongType)()), Nil)
      val subquery = SubqueryExec("scalar", child)
      val cpu = ScalarSubquery(subquery, ExprId(1))
      val gpu = GpuScalarSubquery(subquery, ExprId(2))
      val bridge = GpuCpuBridgeExpression(Seq.empty, cpu, LongType, outputNullable = true)

      def unsupported(expr: Expression): Boolean = {
        DriverlessBroadcastEligibility.hasUnsupportedSubquery(
          ProjectExec(Seq(Alias(expr, "s")()), child))
      }

      assert(!unsupported(cpu))
      assert(!unsupported(gpu))
      assert(!unsupported(bridge))
      assert(unsupported(InSubqueryExec(Literal(1L), subquery, ExprId(3))))
    }
  }

  test("an eligible join inside a reused adaptive scalar keeps its build Driverless") {
    val spark = session.newSession()
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.withActive {
      val plan = spark.sql("""SELECT /*+ BROADCAST(b) */ MAX(a.id)
        FROM range(10) a JOIN range(7) b ON a.id = b.id""").queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec]
      plan.executedPlan.foreach {
        case exchange: BroadcastExchangeExec =>
          exchange.setTagValue(DriverlessBroadcastStage.eligible, true)
        case _ =>
      }
      val scalar = ScalarSubquery(ReusedSubqueryExec(SubqueryExec("shared", plan)), ExprId(1))
      val outer = ProjectExec(Seq(Alias(scalar, "s")()), EmptyColumnarPlan())
      assert(DriverlessBroadcastEligibility.sharedBuilds(outer).isEmpty)
    }
  }

  test("a payload consumer inside a reused adaptive scalar blocks its build only with reuse") {
    val spark = session.newSession()
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.withActive {
      val plan = spark.sql("""SELECT MAX(a.id) FROM range(10) a
        WHERE a.id NOT IN (SELECT id FROM range(7))""").queryExecution.executedPlan
        .asInstanceOf[AdaptiveSparkPlanExec]
      val scalar = ScalarSubquery(ReusedSubqueryExec(SubqueryExec("shared", plan)), ExprId(1))
      val outer = ProjectExec(Seq(Alias(scalar, "s")()), EmptyColumnarPlan())
      assert(DriverlessBroadcastEligibility.sharedBuilds(outer).nonEmpty)
      spark.conf.set("spark.sql.exchange.reuse", "false")
      assert(DriverlessBroadcastEligibility.sharedBuilds(outer).isEmpty)
    }
  }

  test("a nested DPP placeholder protects only its own adaptive plan") {
    val spark = session.newSession()
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.conf.set("spark.sql.optimizer.dynamicPartitionPruning.reuseBroadcastOnly", "true")
    spark.withActive {
      FileUtils.withTempPath { dir =>
        val factPath = s"$dir/fact"
        val dimensionPath = s"$dir/dimension"
        spark.range(8).selectExpr("id AS v", "id % 2 AS k").write.partitionBy("k")
          .parquet(factPath)
        spark.range(2).selectExpr("id AS k", "id AS tag").write.parquet(dimensionPath)
        val dimension = spark.read.parquet(dimensionPath).filter("tag = 1").hint("merge")
        // Without a matching broadcast join in this plan, Spark drops the DPP.
        val plan = spark.read.parquet(factPath).join(dimension, "k").selectExpr("max(v)")
          .queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
        assert(plan.executedPlan.exists(_.expressions.exists(_.exists {
          case subquery: ExecSubqueryExpression =>
            subquery.plan.isInstanceOf[SubqueryAdaptiveBroadcastExec]
          case _ => false
        })))
        val scalar = ScalarSubquery(SubqueryExec("nested", plan), ExprId(1))
        val outer = ProjectExec(Seq(Alias(scalar, "s")()), EmptyColumnarPlan())
        assert(DriverlessBroadcastEligibility.sharedBuilds(plan.executedPlan).nonEmpty)
        assert(DriverlessBroadcastEligibility.sharedBuilds(outer).isEmpty)
      }
    }
  }

  test("adaptive DPP protects its build before Spark inserts the exchange") {
    val spark = session.newSession()
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.withActive {
      val frame = spark.range(7).repartition(2)
      val adaptive = frame.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
      val keys = Seq(adaptive.output.head)
      val dpp = DriverlessBroadcastTestShim.adaptiveSubquery(
        keys, frame.queryExecution.optimizedPlan, adaptive)
      val build = adaptive.executedPlan
      val bound = BindReferences.bindReferences(HashJoin.rewriteKeyExpr(keys), build.output)
      val expected = BroadcastExchangeExec(HashedRelationBroadcastMode(bound), build)
      assert(DriverlessBroadcastEligibility.sharedBuilds(dpp)
        .exists(_.fastEquals(expected.canonicalized)))
    }
  }

  test("a CPU consumer keeps an equivalent shared GPU build on standard broadcast") {
    session.withActive {
      val key = AttributeReference("key", LongType)()
      val probe = EmptyColumnarPlan(Seq(key))
      val child = EmptyColumnarPlan(Seq(key.newInstance()))
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
      val gpu = DriverlessBroadcastTestShim.join(probe, exchange)
      val reused = ReusedExchangeExec(Seq(child.output.head.newInstance()), cpu)
      val standard = BroadcastHashJoinExec(Seq(key), reused.output, Inner, BuildRight,
        None, probe, reused, false)
      Seq(Seq(gpu, standard), Seq(standard, gpu)).foreach { consumers =>
        val plan = UnionExec(consumers)
        val scalar = ScalarSubquery(SubqueryExec("mixed", ProjectExec(Seq(key), plan)), ExprId(4))
        val outer = ProjectExec(Seq(Alias(scalar, "s")()), probe)
        Seq(plan, outer).foreach { consumer =>
          val blocked = DriverlessBroadcastEligibility.sharedBuilds(consumer)
          assert(blocked.exists(_.fastEquals(cpu.canonicalized)))
        }
      }
    }
  }

  test("enabled rewrite preserves CPU joins while converting an eligible GPU join") {
    session.withActive {
      val key = AttributeReference("key", LongType)()
      val probe = GpuRangeExec(0, 4, 1, 1, Seq(key), 1024)
      val child = GpuRangeExec(0, 2, 1, 1, Seq(key.newInstance()), 1024)
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val gpu = DriverlessBroadcastTestShim.join(probe,
        GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu))
      val standard = BroadcastHashJoinExec(Seq(key), cpu.output, Inner, BuildRight,
        None, probe, cpu, false)
      val conf = new RapidsConf(Map(
        "spark.rapids.sql.driverlessBroadcast.enabled" -> "true",
        "spark.rapids.shuffle.mode" -> "UCX",
        "spark.rapids.sql.join.hashTable.reuse" -> "false"))
      if (isDatabricks) {
        assert(DriverlessBroadcastEligibility.planRejections(gpu, conf)
          .exists(_.contains("Databricks")))
        assert(GpuDriverlessBroadcastHashJoinExec.rewrite(gpu, conf) eq gpu)
      } else {
        assert(DriverlessBroadcastEligibility.planRejections(gpu, conf).isEmpty)
        assert(GpuDriverlessBroadcastHashJoinExec.rewrite(gpu, conf)
          .isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
      }
      assert(GpuDriverlessBroadcastHashJoinExec.rewrite(standard, conf) eq standard)
    }
  }

  test("driverless eligibility SQLConf overload respects hash-table reuse and GPU shuffle") {
    session.withActive {
      val key = AttributeReference("key", LongType)()
      val probe = GpuRangeExec(0, 4, 1, 1, Seq(key), 1024)
      val child = GpuRangeExec(0, 2, 1, 1, Seq(key.newInstance()), 1024)
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val gpu = DriverlessBroadcastTestShim.join(probe,
        GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu))

      def makeSqlConf(shuffleEnabled: Boolean, hashTableReuse: Boolean): SQLConf = {
        val sqlConf = new SQLConf()
        sqlConf.setConfString(RapidsConf.SHUFFLE_MANAGER_ENABLED.key, shuffleEnabled.toString)
        sqlConf.setConfString(RapidsConf.SHUFFLE_MANAGER_MODE.key, "UCX")
        sqlConf.setConfString(RapidsConf.HASH_TABLE_REUSE.key, hashTableReuse.toString)
        sqlConf
      }

      val eligibleConf = makeSqlConf(shuffleEnabled = true, hashTableReuse = false)
      assert(GpuShuffleEnv.useGPUShuffle(eligibleConf))
      val eligibleAnalysis = DriverlessBroadcastEligibility.analyze(gpu, eligibleConf)
      assert(eligibleAnalysis.reasons ===
        DriverlessBroadcastEligibility.analyze(gpu, new RapidsConf(eligibleConf)).reasons)
      if (isDatabricks) {
        assert(eligibleAnalysis.reasons.exists(_.contains("Databricks")))
      } else {
        assert(eligibleAnalysis.reasons.isEmpty)
      }

      val reuseConf = makeSqlConf(shuffleEnabled = true, hashTableReuse = true)
      val reuseAnalysis = DriverlessBroadcastEligibility.analyze(gpu, reuseConf)
      assert(reuseAnalysis.reasons.contains("hash-table reuse is enabled"))
      assert(reuseAnalysis.reasons ===
        DriverlessBroadcastEligibility.analyze(gpu, new RapidsConf(reuseConf)).reasons)

      val disabledConf = makeSqlConf(shuffleEnabled = false, hashTableReuse = false)
      assert(!GpuShuffleEnv.useGPUShuffle(disabledConf))
      val disabledAnalysis = DriverlessBroadcastEligibility.analyze(gpu, disabledConf)
      assert(disabledAnalysis.reasons.contains("GPU shuffle is unavailable"))
      assert(disabledAnalysis.reasons ===
        DriverlessBroadcastEligibility.analyze(gpu, new RapidsConf(disabledConf)).reasons)
    }
  }

  test("driverless policy follows each row-based checksum flag and its reset") {
    session.withActive {
      val conf = new RapidsConf(Map("spark.rapids.shuffle.mode" -> "UCX"))
      val keys = Seq(RowBasedShuffleChecksumConf.ChecksumEnabledKey,
        RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey)
      val baseline = DriverlessBroadcastPolicy.rejections(conf)
      assert(baseline.exists(_.contains("Databricks")) == isDatabricks)
      assert(baseline.forall(_.contains("Databricks")))
      keys.foreach { key =>
        session.conf.set(key, "true")
        try {
          assert(DriverlessBroadcastPolicy.rejections(conf)
            .exists(_.contains("row-based shuffle checksums")))
        } finally {
          session.conf.set(key, "false")
        }
      }
      assert(DriverlessBroadcastPolicy.rejections(conf) == baseline)
    }
  }

  test("broadcast conversion preserves CPU tags before adding driverless tags") {
    session.withActive {
      Seq(false, true).foreach { enabled =>
        val logical = Range(0L, 10L, 1L, Some(1))
        val child = RangeExec(logical)
        child.setLogicalLink(logical)
        val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
        val opaqueTag = TreeNodeTag[String]("test.driverless.cpu.tag")
        cpu.setTagValue(opaqueTag, "carried-value")
        cpu.setTagValue(DriverlessBroadcastStage.eligible, true)
        cpu.setTagValue(GpuTransitionOverrides.aqeQueryStageExchange, true)
        cpu.setLogicalLink(logical)
        val conf = new RapidsConf(Map(
          "spark.rapids.sql.driverlessBroadcast.enabled" -> enabled.toString))
        val meta = GpuOverrides.wrapPlan(cpu, conf, None)
        meta.tagForGpu()
        assert(meta.canThisBeReplaced)
        val converted = meta.convertIfNeeded().asInstanceOf[GpuBroadcastExchangeExec]
        assert(converted.getTagValue(opaqueTag).contains("carried-value"))
        assert(converted.getTagValue(DriverlessBroadcastStage.eligible).contains(true))
        assert(converted.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
        assert(converted.getTagValue(SparkPlan.LOGICAL_PLAN_TAG).exists(_ eq logical))
      }
    }
  }

  test("AQE build tagging respects platform admission before materialization") {
    val enabledSession = session.newSession()
    enabledSession.conf.set("spark.rapids.sql.driverlessBroadcast.enabled", "true")
    enabledSession.conf.set("spark.sql.adaptive.enabled", "true")
    enabledSession.withActive {
      val key = AttributeReference("key", LongType)()
      val probe = EmptyColumnarPlan(Seq(key))
      val child = EmptyColumnarPlan(Seq(key.newInstance()))
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val original = BroadcastHashJoinExec(Seq(key), cpu.output, Inner, BuildRight,
        None, probe, cpu, false)
      val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(
        cpu.canonicalized.asInstanceOf[BroadcastExchangeExec])
      val converted = DriverlessBroadcastTestShim.join(probe, exchange)
      DriverlessBroadcastStage.tagEligibleBuilds(original, converted)
      assert(cpu.getTagValue(DriverlessBroadcastStage.eligible).contains(true) == !isDatabricks)
      assert(exchange.admittedDriverlessShuffle.isEmpty)
    }
  }

  test("GpuQueryStagePrepOverrides converts and tags builds only when AQE and driverless are on") {
    val conversions = new AtomicInteger(0)
    val listener: GpuOverridesListener = (_, _, _) => conversions.incrementAndGet()
    GpuOverrides.addListener(listener)
    try {
      Seq((true, false), (false, true), (true, true)).foreach { case (aqe, driverless) =>
        val testSession = session.newSession()
        testSession.conf.set(RapidsConf.SQL_ENABLED.key, "true")
        testSession.conf.set(RapidsConf.EXPLAIN.key, "NONE")
        testSession.conf.set("spark.sql.adaptive.enabled", aqe.toString)
        testSession.conf.set(RapidsConf.DRIVERLESS_BROADCAST_ENABLED.key, driverless.toString)
        testSession.withActive {
          val probe = RangeExec(Range(0L, 4L, 1L, Some(1)))
          val buildInput = RangeExec(Range(0L, 4L, 1L, Some(1)))
          val build = BroadcastExchangeExec(
            HashedRelationBroadcastMode(buildInput.output), buildInput)
          val join = BroadcastHashJoinExec(probe.output, build.output, Inner, BuildRight,
            None, probe, build, false)
          conversions.set(0)
          val res = GpuQueryStagePrepOverrides(testSession).apply(join)
          assert(res eq join)
          assert(build.getTagValue(GpuTransitionOverrides.aqeQueryStageExchange).contains(true))
          if (aqe && driverless) {
            assert(conversions.get() == 1)
            assert(build.getTagValue(DriverlessBroadcastStage.eligible).contains(true) ==
              !isDatabricks)
          } else {
            assert(conversions.get() == 0)
            assert(build.getTagValue(DriverlessBroadcastStage.eligible).isEmpty)
          }
        }
      }
    } finally {
      GpuOverrides.removeListener(listener)
    }
  }

  test("AQE build reuse preserves the executed producer and its published read metric") {
    session.withActive {
      val enabled = "spark.rapids.sql.driverlessBroadcast.enabled"
      val adaptive = "spark.sql.adaptive.enabled"
      val previous = Seq(enabled, adaptive).map(key => key -> session.conf.getOption(key))
      session.conf.set(enabled, "true")
      session.conf.set(adaptive, "true")
      try {
        val key = AttributeReference("key", LongType)()
        val child = EmptyColumnarPlan(Seq(key.newInstance()))
        val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
        val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
        exchange.setTagValue(DriverlessBroadcastStage.eligible, true)
        val token = exchange.relationFuture.get(30, TimeUnit.SECONDS)
        try {
          val producer = exchange.admittedDriverlessShuffle.get
          val probe = GpuRangeExec(0, 4, 1, 1, Seq(key), 1024)
          val stage = DriverlessBroadcastTestShim.stage(exchange, cpu.canonicalized)
          val logical = session.range(0).queryExecution.logical
          stage.setLogicalLink(logical)
          val join = DriverlessBroadcastTestShim.join(probe, stage)
          val conf = new RapidsConf(session.conf.getAll)
          val rewritten = GpuDriverlessBroadcastHashJoinExec.rewrite(join, conf)
          if (isDatabricks) {
            assert(rewritten eq join)
          } else {
            val native = rewritten.asInstanceOf[GpuDriverlessBroadcastHashJoinExec]
            val build = native.right.asInstanceOf[ReusedExchangeExec]
            assert(build.child eq producer)
            assert(build.logicalLink.contains(logical))

            var rewrittenProducers = 0
            val transformed = native.transformUp {
              case shuffle: GpuShuffleExchangeExec =>
                rewrittenProducers += 1
                shuffle.withNewChildren(Seq(GpuCoalesceBatches(shuffle.child, TargetSize(1024))))
            }.asInstanceOf[GpuDriverlessBroadcastHashJoinExec]
            assert(rewrittenProducers == 0)
            assert(transformed.right.asInstanceOf[ReusedExchangeExec].child eq producer)

            val readMetric = producer.getOpTimeNewMetric.get
            readMetric.set(17)
            assert(transformed.getDescendantOpTimeMetrics.contains(readMetric))
            assert(transformed.getDescendantOpTimeMetrics.find(_ eq readMetric).get.value == 17)
            val metricId = producer.metrics(GpuMetric.OP_TIME_NEW_SHUFFLE_READ).id
            assert(DriverlessBroadcastPlanInfoTestSupport.metricIds(transformed).contains(metricId))
          }
        } finally {
          token.destroy()
        }
      } finally {
        previous.foreach {
          case (key, Some(value)) => session.conf.set(key, value)
          case (key, None) => session.conf.unset(key)
        }
      }
    }
  }

  test("GPU validation descends through reuse and still rejects a CPU subtree") {
    session.withActive {
      val key = AttributeReference("key", LongType)()
      val gpu = GpuRangeExec(0, 4, 1, 1, Seq(key), 1024)
      val shuffle = GpuShuffleExchangeExec(GpuSinglePartitioning, gpu,
        ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
      val conf = new RapidsConf(Map("spark.rapids.sql.driverlessBroadcast.enabled" -> "true"))
      (new GpuTransitionOverrides).assertIsOnTheGpu(
        ReusedExchangeExec(Seq(key.newInstance()), shuffle), conf)
      val cpu = session.range(4).queryExecution.sparkPlan
      val invalid = GpuShuffleExchangeExec(GpuSinglePartitioning, cpu,
        ENSURE_REQUIREMENTS)(GpuSinglePartitioning)
      val error = intercept[IllegalArgumentException] {
        (new GpuTransitionOverrides).assertIsOnTheGpu(ReusedExchangeExec(cpu.output, invalid), conf)
      }
      assert(error.getMessage.contains("Part of the plan is not columnar"))
    }
  }

  test("AQE rejects oversized materialized row counts before publishing a build token") {
    val enabledSession = session.newSession()
    enabledSession.conf.set("spark.rapids.sql.driverlessBroadcast.enabled", "true")
    enabledSession.withActive {
      val child = EmptyColumnarPlan()
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
      val stage = new DriverlessBroadcastStage(exchange, enabledSession.sparkContext)
      stage.shuffle.metrics(GpuMetric.NUM_OUTPUT_ROWS).set(Int.MaxValue.toLong + 1)
      val error = intercept[IllegalArgumentException] { stage.materialize() }
      assert(error.getMessage.contains("single cuDF batch"))
      assert(!stage.isAdmitted && stage.mapStatistics.isEmpty)
    }
  }

  test("AQE enforces the standard byte limit before publishing a build token") {
    val enabledSession = session.newSession()
    enabledSession.conf.set("spark.rapids.sql.driverlessBroadcast.enabled", "true")
    enabledSession.withActive {
      val child = EmptyColumnarPlan()
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
      val stage = new DriverlessBroadcastStage(exchange, enabledSession.sparkContext)
      val maximum = BroadcastExchangeShims
        .getMaxBroadcastTableBytes(enabledSession.sessionState.conf)
      stage.shuffle.metrics(GpuShuffleExchangeExecBase.METRIC_DATA_SIZE).set(maximum)
      val error = intercept[SparkException] { stage.materialize() }
      assert(error.getMessage.contains("Cannot broadcast the table"))
      assert(!stage.isAdmitted && stage.mapStatistics.isEmpty)
    }
  }

  test("non-AQE retains standard broadcast when the logical build estimate exceeds its limit") {
    session.withActive {
      val key = AttributeReference("key", LongType)()
      val probe = GpuRangeExec(0, 4, 1, 1, Seq(key), 1024)
      val child = GpuRangeExec(0, 2, 1, 1, Seq(key.newInstance()), 1024)
      val cpuChild = EmptyColumnarPlan(child.output)
      cpuChild.setLogicalLink(session.range(100000000000L).queryExecution.logical)
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, cpuChild)
      val exchange = GpuBroadcastExchangeExec(IdentityBroadcastMode, child)(cpu)
      DriverlessBroadcastEligibility.preserveBuildEstimate(cpu, exchange)
      assert(child.logicalLink.isEmpty)
      val join = DriverlessBroadcastTestShim.join(probe, exchange)
      val conf = new RapidsConf(Map("spark.rapids.sql.driverlessBroadcast.enabled" -> "true",
        "spark.rapids.shuffle.mode" -> "UCX", "spark.rapids.sql.join.hashTable.reuse" -> "false"))
      val analysis = DriverlessBroadcastEligibility.analyze(join, conf)
      val expectedReason = if (isDatabricks) "Databricks" else "byte limit"
      assert(analysis.rejection(join, Some(exchange)).exists(_.contains(expectedReason)))
      assert(GpuDriverlessBroadcastHashJoinExec.rewrite(join, conf) eq join)
    }
  }

  test("old fetch protocol is checked from the application when a session enables driverless") {
    session.withActive {
      val appConf = SparkEnv.get.conf
      val key = "spark.shuffle.useOldFetchProtocol"
      val previous = appConf.getOption(key)
      try {
        appConf.set(key, "true")
        val attribute = AttributeReference("key", LongType)()
        val probe = GpuRangeExec(0, 4, 1, 1, Seq(attribute), 1024)
        val build = GpuRangeExec(0, 2, 1, 1, Seq(attribute.newInstance()), 1024)
        val cpu = BroadcastExchangeExec(IdentityBroadcastMode, build)
        val join = DriverlessBroadcastTestShim.join(probe,
          GpuBroadcastExchangeExec(IdentityBroadcastMode, build)(cpu))
        val enabled = new RapidsConf(Map("spark.rapids.sql.driverlessBroadcast.enabled" -> "true",
          "spark.rapids.shuffle.mode" -> "UCX",
          "spark.rapids.sql.join.hashTable.reuse" -> "false"))
        assert(GpuDriverlessBroadcastHashJoinExec.rewrite(join,
          new RapidsConf(Map.empty[String, String])) eq join)
        if (isDatabricks) {
          assert(GpuDriverlessBroadcastHashJoinExec.rewrite(join, enabled) eq join)
        } else {
          val error = intercept[SparkException] {
            GpuDriverlessBroadcastHashJoinExec.rewrite(join, enabled)
          }
          assert(error.getMessage.contains(key + "=true"))
        }
        appConf.set(key, "false")
        val rewritten = GpuDriverlessBroadcastHashJoinExec.rewrite(join, enabled)
        if (isDatabricks) {
          assert(rewritten eq join)
        } else {
          assert(rewritten.isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
        }
      } finally {
        previous match {
          case Some(value) => appConf.set(key, value)
          case None => appConf.remove(key)
        }
      }
    }
  }

  test("AQE cancellation retains the standard incomplete-broadcast behavior") {
    session.withActive {
      val child = EmptyColumnarPlan()
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val pending = new GpuBroadcastExchangeExecBase.BroadcastFuture[Broadcast[Any]]
      val exchange = new ControlledExchange(child, cpu, pending)
      assert(exchange.relationFuture eq pending)
      DriverlessBroadcastTestShim.cancel(
        DriverlessBroadcastTestShim.stage(exchange, cpu.canonicalized))
      assert(pending.isCancelled)
    }
  }

  test("AQE cancellation reaches a late standard fallback after token completion") {
    val enabledSession = session.newSession()
    enabledSession.conf.set("spark.rapids.sql.driverlessBroadcast.enabled", "true")
    enabledSession.withActive {
      val child = EmptyColumnarPlan()
      val cpu = BroadcastExchangeExec(IdentityBroadcastMode, child)
      val token = new GpuBroadcastExchangeExecBase.BroadcastFuture[Broadcast[Any]]
      val exchange = new ControlledExchange(child, cpu, token)
      val pending = new GpuBroadcastExchangeExecBase.BroadcastFuture[Broadcast[Any]]
      val fallbackStarted = new CountDownLatch(1)
      val fallback = new ControlledExchange(child, cpu, pending,
        () => fallbackStarted.countDown())
      val stage = new DriverlessBroadcastStage(exchange, enabledSession.sparkContext) {
        override protected val standard: GpuBroadcastExchangeExec = fallback
      }
      val tokenValue = stage.materialize().get
      token.complete(tokenValue)
      assert(stage.isAdmitted)
      // Initialize the real exchange's lazy stage slot, then install a controlled stage
      // without requiring GPU allocation to exercise Spark's cancellation contract.
      assert(exchange.admittedDriverlessBuild.isEmpty)
      val stageField = classOf[GpuBroadcastExchangeExec].getDeclaredFields
        .find(_.getName == "driverlessStage").get
      stageField.setAccessible(true)
      stageField.set(exchange, Some(stage))
      assert(exchange.relationFuture eq token)
      val failure = new AtomicReference[Throwable]()
      val waiter = new Thread(new Runnable {
        override def run(): Unit = enabledSession.withActive {
          try {
            stage.standardBroadcast()
          } catch {
            case error: Throwable => failure.set(error)
          }
        }
      })
      try {
        waiter.start()
        assert(fallbackStarted.await(5, TimeUnit.SECONDS))
        assert(exchange.relationFuture eq pending)
        assert(!pending.isDone && waiter.isAlive, Option(failure.get()).toString)
        DriverlessBroadcastTestShim.cancel(
          DriverlessBroadcastTestShim.stage(exchange, cpu.canonicalized))
        waiter.join(5000)
        assert(pending.isCancelled)
        assert(!waiter.isAlive && failure.get() != null)
        assert(token.isDone && !token.isCancelled)
      } finally {
        pending.cancel(true)
        waiter.join(5000)
        tokenValue.destroy()
      }
    }
  }
}
