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

import java.nio.file.Files

import com.nvidia.spark.rapids.{DatabricksShimVersion, GpuCpuBridgeExpression, RowBasedShuffleChecksumConf, ShimLoader}
import org.scalatest.{BeforeAndAfterAll, Outcome}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.{Alias, AttributeReference, BindReferences, ExprId, Literal}
import org.apache.spark.sql.execution.{InSubqueryExec, ProjectExec, ReusedSubqueryExec, ScalarSubquery, SparkPlan, SubqueryExec}
import org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec
import org.apache.spark.sql.execution.exchange.BroadcastExchangeExec
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, HashedRelationBroadcastMode, HashJoin}
import org.apache.spark.sql.rapids.GpuScalarSubquery
import org.apache.spark.sql.types.LongType
import org.apache.spark.util.Utils

/** Planning only: GPU execution and scalar-result parity are covered by shuffle_broadcast_test. */
class DriverlessBroadcastSubquerySuite extends AnyFunSuite with BeforeAndAfterAll {
  private var session: SparkSession = _
  private val directory = Files.createTempDirectory("driverless-subqueries").toFile

  override protected def withFixture(test: NoArgTest): Outcome = {
    assume(!ShimLoader.getShimVersion.isInstanceOf[DatabricksShimVersion],
      "Databricks plans no driverless broadcast")
    super.withFixture(test)
  }

  override def beforeAll(): Unit = {
    super.beforeAll()
    session = SparkSession.builder().master("local[2]").appName(getClass.getSimpleName)
      .config("spark.ui.enabled", "false")
      .config("spark.sql.extensions", "com.nvidia.spark.rapids.SQLExecPlugin")
      .config("spark.shuffle.manager", ShimLoader.getRapidsShuffleManagerClass)
      .config("spark.rapids.shuffle.mode", "UCX")
      .config(RowBasedShuffleChecksumConf.ChecksumEnabledKey, "false")
      .config(RowBasedShuffleChecksumConf.ChecksumMismatchFullRetryKey, "false")
      .config("spark.rapids.sql.join.hashTable.reuse", "false")
      .config("spark.cudf.sql.driverlessBroadcast.enabled", "true")
      .config("spark.sql.shuffle.partitions", "2")
      .config("spark.sql.ansi.enabled", "false")
      .config("spark.sql.broadcastExchange.maxThreadThreshold", "1")
      .config("spark.sql.exchange.reuse", "true")
      .config("spark.sql.optimizer.dynamicPartitionPruning.reuseBroadcastOnly", "true")
      .config("spark.cudf.sql.enabled", "false")
      .getOrCreate()
    session.range(128).selectExpr("id AS v", "id % 8 AS k")
      .write.partitionBy("k").parquet(new java.io.File(directory, "fact").toString)
    session.range(8).selectExpr("id AS k", "id % 3 AS tag")
      .write.parquet(new java.io.File(directory, "dim").toString)
    session.read.parquet(new java.io.File(directory, "fact").toString)
      .createOrReplaceTempView("subquery_fact")
    session.read.parquet(new java.io.File(directory, "dim").toString)
      .createOrReplaceTempView("subquery_dim")
    session.conf.set("spark.cudf.sql.enabled", "true")
  }

  override def afterAll(): Unit = {
    try {
      if (session != null) session.stop()
      Utils.deleteRecursively(directory)
    } finally {
      super.afterAll()
    }
  }

  private val nested = """SELECT MAX(x.id) FROM range(10) x
    WHERE x.id < (SELECT MAX(id) FROM range(8))"""
  private val nestedLoop = """SELECT /*+ BROADCAST(b) */ MAX(x.id)
    FROM range(7) x JOIN range(7) b ON x.id <= b.id"""
  // Keep the build key nullable so Spark 4.2 retains a null-aware anti join.
  private val anti = """SELECT MAX(x.id) FROM range(7) x
    WHERE x.id NOT IN (
      SELECT IF(id % 13 = 0, CAST(NULL AS BIGINT), id) FROM range(9,11))"""
  private val hash = """SELECT /*+ BROADCAST(b) */ MAX(x.id)
    FROM range(7) x JOIN range(7) b ON x.id = b.id"""
  private val pruning = """SELECT /*+ BROADCAST(i) */ MAX(f.v)
    FROM subquery_fact f JOIN subquery_dim i ON f.k = i.k WHERE i.tag = 1"""

  private def filtered(scalar: String, build: Boolean): String = {
    val left = if (build) {
      "range(10000)"
    } else {
      s"(SELECT * FROM range(10000) WHERE id < ($scalar))"
    }
    val right = if (build) s"(SELECT * FROM range(10) WHERE id < ($scalar))" else "range(10)"
    s"SELECT /*+ BROADCAST(d) */ a.id, d.id FROM $left a JOIN $right d ON a.id % 100 = d.id"
  }

  private def physical(sql: String, aqe: Boolean): SparkPlan = {
    session.conf.set("spark.sql.adaptive.enabled", aqe.toString)
    session.sql(sql).queryExecution.executedPlan match {
      case adaptive: AdaptiveSparkPlanExec => adaptive.executedPlan
      case other => other
    }
  }

  private def assertParent(plan: SparkPlan, aqe: Boolean, driverless: Boolean): Unit = {
    if (aqe) {
      val join = plan.collectFirst { case join: BroadcastHashJoinExec => join }.get
      val build = if (join.buildSide == org.apache.spark.sql.catalyst.optimizer.BuildLeft) {
        join.left
      } else join.right
      val exchange = build.asInstanceOf[BroadcastExchangeExec]
      assert(exchange.getTagValue(DriverlessBroadcastStage.eligible).contains(true) == driverless,
        plan.treeString)
    } else {
      assert(plan.exists(_.isInstanceOf[GpuDriverlessBroadcastHashJoinExec]) == driverless,
        plan.treeString)
      assert(plan.exists(_.isInstanceOf[GpuBroadcastHashJoinExec]) != driverless, plan.treeString)
    }
  }

  Seq(false, true).foreach { aqe =>
    Seq("nested scalar" -> nested, "nested-loop join" -> nestedLoop,
      "null-aware anti join" -> anti, "hash join" -> hash).foreach { case (name, scalar) =>
      Seq(false, true).foreach { build =>
        test(s"$name on build=$build permits the parent with AQE=$aqe") {
          val plan = physical(filtered(scalar, build), aqe)
          assertParent(plan, aqe, driverless = true)
          if (!aqe) {
            val producers = plan.flatMap(_.subqueries)
            name match {
              case "nested-loop join" =>
                assert(producers.exists { producer =>
                  producer.exists(_.isInstanceOf[GpuBroadcastNestedLoopJoinExec])
                })
              case "null-aware anti join" =>
                assert(producers.exists { producer =>
                  producer.exists {
                    case join: GpuBroadcastHashJoinExec => join.isNullAwareAntiJoin
                    case _ => false
                  }
                })
              case "hash join" =>
                assert(producers.exists { producer =>
                  producer.exists(_.isInstanceOf[GpuDriverlessBroadcastHashJoinExec])
                })
              case _ =>
            }
          }
        }
      }
    }

    test(s"a join without subqueries remains Driverless with AQE=$aqe") {
      assertParent(physical("""SELECT /*+ BROADCAST(d) */ a.id, d.id
        FROM range(100) a JOIN range(10) d ON a.id % 10 = d.id""", aqe),
        aqe, driverless = true)
    }

    test(s"the scalar and parent shared-build control with AQE=$aqe") {
      assertParent(physical("""SELECT /*+ BROADCAST(d) */ a.id, d.id
        FROM (SELECT * FROM range(10000) WHERE id < (
          SELECT /*+ BROADCAST(b) */ MAX(x.id)
          FROM range(7) x JOIN range(10) b ON x.id % 100 = b.id)) a
        JOIN range(10) d ON a.id % 100 = d.id""", aqe), aqe, driverless = !aqe)
    }

    Seq(false, true).foreach { buildLeft =>
      Seq(false, true).foreach { projectLeft =>
        test(s"residual scalar projectLeft=$projectLeft buildLeft=$buildLeft AQE=$aqe") {
          val build = if (buildLeft) "a" else "d"
          val scalar = "(SELECT MAX(id) FROM range(7))"
          val condition = if (projectLeft) s"a.id + $scalar < d.id" else s"a.id < d.id + $scalar"
          val plan = physical(s"""SELECT /*+ BROADCAST($build) */ a.id, d.id
            FROM range(100) a JOIN range(10) d ON a.id % 10 = d.id AND $condition""", aqe)
          // With ANSI off, AstUtil extracts the scalar into a left-input projection.
          // An intervening build projection retains the existing standard path.
          assertParent(plan, aqe, driverless = !buildLeft)
        }
      }
    }

    test(s"direct DPP keeps its standard broadcast with AQE=$aqe") {
      val plan = physical("""SELECT /*+ BROADCAST(d) */ f.v, f.k
        FROM subquery_fact f JOIN subquery_dim d ON f.k = d.k WHERE d.tag = 1""", aqe)
      assert(plan.treeString.toLowerCase.contains("dynamicpruning"), plan.treeString)
      assertParent(plan, aqe, driverless = false)
    }

    test(s"DPP inside a scalar with a different build permits the parent with AQE=$aqe") {
      assertParent(physical(filtered(pruning, build = false), aqe), aqe, driverless = true)
    }

    test(s"DPP inside a scalar sharing the parent build stays standard with AQE=$aqe") {
      val plan = physical(s"""SELECT /*+ BROADCAST(d) */ a.id, d.k
        FROM (SELECT * FROM range(10000) WHERE id < ($pruning)) a
        JOIN (SELECT k FROM subquery_dim WHERE tag = 1) d ON a.id % 8 = d.k""", aqe)
      assertParent(plan, aqe, driverless = false)
      assert(DriverlessBroadcastEligibility.sharedBuilds(plan).nonEmpty, plan.treeString)
    }

    test(s"a scalar in a join key permits the parent with AQE=$aqe") {
      assertParent(physical("""SELECT /*+ BROADCAST(d) */ a.id, d.id
        FROM range(100) a JOIN range(10) d
        ON a.id % 10 = d.id + (SELECT MAX(id) FROM range(7))""", aqe),
        aqe, driverless = true)
    }
  }

  test("CPU and GPU scalars, including a CPU bridge, pass the expression guard") {
    session.withActive {
      val child = DriverlessBroadcastTestShim.scan(Seq(AttributeReference("k", LongType)()), Nil)
      val subquery = SubqueryExec("scalar", child)
      val cpu = ScalarSubquery(subquery, ExprId(101))
      val gpu = GpuScalarSubquery(subquery, ExprId(102))
      val bridge = GpuCpuBridgeExpression(Seq.empty, cpu, LongType, outputNullable = true)
      Seq(cpu, gpu, bridge).foreach { scalar =>
        val plan = ProjectExec(Seq(Alias(scalar, "s")()), child)
        assert(!DriverlessBroadcastEligibility.hasUnsupportedSubquery(plan))
      }
    }
  }

  test("a non-scalar executable subquery is still rejected") {
    session.withActive {
      val child = DriverlessBroadcastTestShim.scan(Seq(AttributeReference("k", LongType)()), Nil)
      val in = InSubqueryExec(Literal(1L), SubqueryExec("in", child), ExprId(104), false)
      val plan = ProjectExec(Seq(Alias(in, "s")()), child)
      assert(DriverlessBroadcastEligibility.hasUnsupportedSubquery(plan))
    }
  }

  test("reused scalar wrappers expose standard broadcasts to shared-build analysis") {
    session.withActive {
      session.conf.set("spark.sql.adaptive.enabled", "false")
      session.conf.set("spark.cudf.sql.enabled", "false")
      try {
        val build = BroadcastExchangeExec(
          org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode,
          session.range(7).queryExecution.executedPlan)
        val scalar = ScalarSubquery(ReusedSubqueryExec(SubqueryExec("shared", build)), ExprId(103))
        val plan = ProjectExec(Seq(Alias(scalar, "s")()),
          session.range(1).queryExecution.executedPlan)
        assert(DriverlessBroadcastEligibility.sharedBuilds(plan)
          .exists(_.fastEquals(build.canonicalized)))
      } finally {
        session.conf.set("spark.cudf.sql.enabled", "true")
      }
    }
  }

  test("adaptive DPP reserves its broadcast before the broadcast exchange is inserted") {
    session.withActive {
      session.conf.set("spark.sql.adaptive.enabled", "true")
      session.conf.set("spark.cudf.sql.enabled", "false")
      try {
        val frame = session.range(7).repartition(2)
        val adaptive = frame.queryExecution.executedPlan.asInstanceOf[AdaptiveSparkPlanExec]
        val keys = Seq(adaptive.output.head)
        val dpp = DriverlessBroadcastTestShim.adaptiveSubquery(
          keys, frame.queryExecution.optimizedPlan, adaptive)
        val build = adaptive.executedPlan
        val bound = BindReferences.bindReferences(HashJoin.rewriteKeyExpr(keys), build.output)
        val expected = BroadcastExchangeExec(HashedRelationBroadcastMode(bound), build)
        Seq(dpp, ReusedSubqueryExec(dpp)).foreach { plan =>
          assert(DriverlessBroadcastEligibility.sharedBuilds(plan)
            .exists(_.fastEquals(expected.canonicalized)))
        }
      } finally {
        session.conf.set("spark.cudf.sql.enabled", "true")
      }
    }
  }

}
