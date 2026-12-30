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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, ObjectInputStream, ObjectOutputStream}
import java.util.concurrent.CompletableFuture

import scala.reflect.ClassTag

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.ShimLeafExecNode
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{doReturn, mock, spy, when}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.rapids.shims.GpuShuffleExchangeExec
import org.apache.spark.rdd.{MapPartitionsRDD, RDD, RDDOperationScope, ZippedPartitionsRDD2}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, Expression, ExprId}
import org.apache.spark.sql.catalyst.plans.{ExistenceJoin, FullOuter, Inner, JoinType, LeftAnti, LeftOuter, LeftSemi, RightOuter}
import org.apache.spark.sql.catalyst.plans.physical.IdentityBroadcastMode
import org.apache.spark.sql.execution.{BaseSubqueryExec, LeafExecNode, SparkPlan}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.{GpuAdd, GpuGreaterThan, GpuScalarSubquery}
import org.apache.spark.sql.types.{BooleanType, IntegerType, StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

object GpuHashJoinRddSuite {
  private case class NonSerializablePlan(
      @transient private val sc: SparkContext,
      override val output: Seq[Attribute],
      serializable: Boolean = false) extends ShimLeafExecNode with GpuExec {
    private val marker: AnyRef = if (serializable) null else new Object()
    override lazy val allMetrics: Map[String, GpuMetric] = Map.empty
    override protected def doExecute(): RDD[InternalRow] = throw new UnsupportedOperationException
    override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
      require(serializable || marker != null)
      sc.parallelize(Seq.empty[ColumnarBatch], 2)
    }
  }

  private case class TestBroadcastHashJoinExec(
      leftKeys: Seq[Expression], rightKeys: Seq[Expression], joinType: JoinType,
      buildSide: GpuBuildSide, override val condition: Option[Expression],
      left: SparkPlan, right: SparkPlan, isNullAwareAntiJoin: Boolean)
    extends GpuBroadcastHashJoinExecBase(
      leftKeys, rightKeys, joinType, buildSide, condition, left, right, isNullAwareAntiJoin)

  private case class DummySubqueryExec(
      override val name: String,
      override val child: SparkPlan) extends BaseSubqueryExec with LeafExecNode {
    override def output: Seq[Attribute] = child.output
    override protected def doExecute(): RDD[InternalRow] = throw new UnsupportedOperationException
    override def executeCollect(): Array[InternalRow] = Array(InternalRow(42))
  }
}

class GpuHashJoinRddSuite extends AnyFunSuite with BeforeAndAfterAll {
  import GpuHashJoinRddSuite._

  private var spark: SparkSession = _
  private var sc: SparkContext = _
  private var broadcastRel: Broadcast[Any] = _

  private val lk = AttributeReference("lk", IntegerType, nullable = true)()
  private val lv = AttributeReference("lv", IntegerType, nullable = true)()
  private val rk = AttributeReference("rk", IntegerType, nullable = true)()
  private val rv = AttributeReference("rv", IntegerType, nullable = true)()
  private val rvExtra = AttributeReference("rv_extra", IntegerType, nullable = true)()
  private val existsAttr = AttributeReference("exists", BooleanType, nullable = false)()
  private val leftAttrs = Seq(lk, lv)
  private val rightAttrs = Seq(rv, rk, rvExtra)
  private val joinCond = GpuGreaterThan(lv, rv)

  override def beforeAll(): Unit = {
    super.beforeAll()
    SparkSession.clearActiveSession()
    SparkSession.clearDefaultSession()
    spark = SparkSession.builder().master("local[1]").appName("GpuHashJoinRddSuite")
      .config("spark.ui.enabled", "false")
      .config("spark.driver.host", "127.0.0.1")
      .config("spark.driver.bindAddress", "127.0.0.1")
      .getOrCreate()
    sc = spark.sparkContext
    broadcastRel = sc.broadcast("empty-placeholder": Any)
  }

  override def afterAll(): Unit = {
    try {
      if (broadcastRel != null) broadcastRel.destroy()
      if (spark != null) spark.stop()
    } finally {
      SparkSession.clearActiveSession()
      SparkSession.clearDefaultSession()
      super.afterAll()
    }
  }

  private def roundTripClean(obj: AnyRef, allowed: Set[SparkPlan] = Set.empty): AnyRef = {
    val allowedCanonical = allowed.map(_.canonicalized)
    val bytes = new ByteArrayOutputStream()
    val oos = new ObjectOutputStream(bytes) {
      enableReplaceObject(true)
      override def replaceObject(o: AnyRef): AnyRef = o match {
        case p: SparkPlan
            if !allowed.exists(_ eq p) && !allowedCanonical.contains(p) =>
          fail(s"Task closure captured unexpected SparkPlan: ${p.getClass.getName}")
        case _: SQLConf => fail("Task closure captured SQLConf")
        case other => super.replaceObject(other)
      }
    }
    withResource(oos)(_.writeObject(obj))
    withResource(new ObjectInputStream(new ByteArrayInputStream(bytes.toByteArray)))(_.readObject())
  }

  private def checkRdd[R <: RDD[_]: ClassTag](
      rdd: RDD[_], allowed: Set[SparkPlan] = Set.empty): Unit = {
    val cls = implicitly[ClassTag[R]].runtimeClass
    assert(rdd.getClass == cls)
    assert(roundTripClean(rdd, allowed).getClass == cls)
  }

  private def mockBroadcast(output: Seq[Attribute]): GpuBroadcastExchangeExec = {
    val ex = spy(GpuBroadcastExchangeExec(IdentityBroadcastMode, NonSerializablePlan(sc, output))(
      null))
    doReturn(CompletableFuture.completedFuture(broadcastRel), Nil: _*).when(ex).relationFuture
    ex
  }

  private def mockShuffle(
      output: Seq[Attribute], buildRdd: RDD[ColumnarBatch]): GpuShuffleExchangeExec = {
    val ex = mock(classOf[GpuShuffleExchangeExec])
    when(ex.output).thenReturn(output)
    when(ex.schema).thenReturn(
      StructType(output.map(a => StructField(a.name, a.dataType, a.nullable, a.metadata))))
    when(ex.executeDriverlessBroadcastBuild(any(), any(), any(), any())).thenReturn(buildRdd)
    ex
  }

  private def withConf[T](reuse: Boolean = false, subPart: Option[Boolean] = None)(
      body: SQLConf => T): T = {
    val conf = new SQLConf()
    conf.setConfString(RapidsConf.HASH_TABLE_REUSE.key, reuse.toString)
    subPart.foreach { sp =>
      conf.setConfString(RapidsConf.TEST_CONF.key, "true")
      conf.setConfString(RapidsConf.HASH_SUB_PARTITION_TEST_ENABLED.key, sp.toString)
    }
    SQLConf.withExistingConf(conf)(body(conf))
  }

  test("serialization guard rejects captured SparkPlan and SQLConf") {
    intercept[org.scalatest.exceptions.TestFailedException](
      roundTripClean(NonSerializablePlan(sc, Seq(lk))))
    intercept[org.scalatest.exceptions.TestFailedException](roundTripClean(new SQLConf()))
  }

  test("GpuBroadcastHashJoinExecBase builds clean MapPartitionsRDD and inherits active scope") {
    val cases = Seq(
      (Inner, GpuBuildRight, None, false, false),
      (Inner, GpuBuildLeft, Some(joinCond), false, true),
      (LeftOuter, GpuBuildRight, Some(joinCond), false, true),
      (LeftOuter, GpuBuildLeft, None, false, false),
      (RightOuter, GpuBuildRight, None, false, true),
      (RightOuter, GpuBuildLeft, Some(joinCond), false, false),
      (FullOuter, GpuBuildRight, Some(joinCond), false, true),
      (LeftSemi, GpuBuildRight, None, false, true),
      (LeftAnti, GpuBuildRight, None, false, false),
      (LeftAnti, GpuBuildRight, None, true, true),
      (ExistenceJoin(existsAttr), GpuBuildRight, Some(joinCond), false, false))
    for ((jt, side, cond, nullAware, reuse) <- cases) {
      withConf(reuse = reuse) { _ =>
        val (l, r) = if (side == GpuBuildRight) {
          (NonSerializablePlan(sc, leftAttrs), mockBroadcast(rightAttrs))
        } else {
          (mockBroadcast(leftAttrs), NonSerializablePlan(sc, rightAttrs))
        }
        val join = TestBroadcastHashJoinExec(Seq(lk), Seq(rk), jt, side, cond, l, r, nullAware)
        val rdd = join.internalDoExecuteColumnar()
        assert(rdd.scope.isEmpty)
        checkRdd[MapPartitionsRDD[_, _]](rdd)
        val cfg = GpuHashJoin.extractJoinConfig(join)
        val (buildOrd, streamOrd, expStreamOut) =
          if (side == GpuBuildLeft) (0, 1, rightAttrs) else (1, 0, leftAttrs)
        assert(cfg.joinType == jt && cfg.buildSide == side)
        assert(!cfg.compareNullsEqual && !cfg.filterOutNull)
        assert(cfg.leftOutputSize == leftAttrs.size && cfg.rightOutputSize == rightAttrs.size)
        assert(cfg.streamedOutput == expStreamOut)
        assert(cfg.boundBuildKeys.map(_.asInstanceOf[GpuBoundReference].ordinal) == Seq(buildOrd))
        assert(cfg.boundStreamKeys.map(_.asInstanceOf[GpuBoundReference].ordinal) == Seq(streamOrd))
        assert(cfg.condition == cond)
        assert(cfg.boundConditionLeftRight.map(_.collect {
          case b: GpuBoundReference => b.ordinal
        }) == cond.map(_ => Seq(1, 2)))
      }
    }

    val structType = StructType(Seq(StructField("f", IntegerType, nullable = true)))
    val lsk = AttributeReference("lsk", structType, nullable = true)()
    val rsk = AttributeReference("rsk", structType, nullable = true)()
    val structCases = Seq(
      (Inner, GpuBuildRight, true, true),
      (RightOuter, GpuBuildRight, true, false),
      (LeftOuter, GpuBuildLeft, true, false),
      (FullOuter, GpuBuildRight, false, false))
    for ((jt, side, expNullsEq, expFilterNull) <- structCases) {
      withConf() { _ =>
        val (l, r) = if (side == GpuBuildRight) {
          (NonSerializablePlan(sc, Seq(lsk)), mockBroadcast(Seq(rsk)))
        } else {
          (mockBroadcast(Seq(lsk)), NonSerializablePlan(sc, Seq(rsk)))
        }
        val join = TestBroadcastHashJoinExec(Seq(lsk), Seq(rsk), jt, side, None, l, r, false)
        checkRdd[MapPartitionsRDD[_, _]](join.internalDoExecuteColumnar())
        val cfg = GpuHashJoin.extractJoinConfig(join)
        assert(cfg.compareNullsEqual == expNullsEq)
        assert(cfg.filterOutNull == expFilterNull)
      }
    }

    val scope = new RDDOperationScope("GpuBroadcastHashJoin", id = "77")
    withConf() { _ =>
      val join = TestBroadcastHashJoinExec(Seq(lk), Seq(rk), Inner, GpuBuildRight, None,
        NonSerializablePlan(sc, Seq(lk)), mockBroadcast(Seq(rk)), false)
      sc.setLocalProperty(SparkContext.RDD_SCOPE_KEY, scope.toJson)
      val rdd = try join.internalDoExecuteColumnar() finally {
        sc.setLocalProperty(SparkContext.RDD_SCOPE_KEY, null)
      }
      assert(rdd.scope.map(_.toJson).contains(scope.toJson))
      checkRdd[MapPartitionsRDD[_, _]](rdd)
    }
  }

  test("GpuBroadcastHashJoinExecBase build-side projections and scalar subqueries stay clean") {
    val p1 = GpuAlias(GpuAdd(rv, GpuLiteral(1, IntegerType), false)(), "rv1")()
    val p2 = GpuAlias(GpuAdd(p1.toAttribute, GpuLiteral(2, IntegerType), false)(), "rv2")()
    val subqInput = NonSerializablePlan(
      sc, Seq(AttributeReference("sq", IntegerType)()), serializable = true)
    val subqExec = DummySubqueryExec("scalar_subq", subqInput)
    val scalarSubq = GpuScalarSubquery(subqExec, ExprId(999))
    scalarSubq.updateResult()
    val subqProj = GpuAlias(GpuAdd(rv, scalarSubq, false)(), "rv_sq")()

    for (reuse <- Seq(false, true)) {
      withConf(reuse = reuse) { _ =>
        val stacked = GpuProjectExec(List(rk, p2),
          GpuProjectExec(List(rk, p1), mockBroadcast(rightAttrs))())()
        val j1 = TestBroadcastHashJoinExec(Seq(lk), Seq(rk), Inner, GpuBuildRight,
          Some(GpuGreaterThan(lk, p2.toAttribute)), NonSerializablePlan(sc, Seq(lk)), stacked,
          false)
        checkRdd[MapPartitionsRDD[_, _]](j1.internalDoExecuteColumnar())

        val j2 = TestBroadcastHashJoinExec(Seq(lk), Seq(rk), LeftOuter, GpuBuildRight,
          Some(GpuGreaterThan(lk, scalarSubq)), NonSerializablePlan(sc, Seq(lk)),
          GpuProjectExec(List(rk, subqProj), mockBroadcast(rightAttrs))(), false)
        checkRdd[MapPartitionsRDD[_, _]](j2.internalDoExecuteColumnar(), Set(subqExec, subqInput))
      }
    }
  }

  test("GpuDriverlessBroadcastHashJoinExec and GpuShuffledHashJoinExec do not capture plan") {
    val dummyBuildRdd = sc.parallelize(Seq.empty[ColumnarBatch], 1)
    val fallbackBroadcast = mock(classOf[GpuBroadcastExchangeExec])
    for (side <- Seq(GpuBuildRight, GpuBuildLeft); cond <- Seq(None, Some(joinCond))) {
      withConf() { _ =>
        val (l, r) = if (side == GpuBuildRight) {
          (NonSerializablePlan(sc, leftAttrs), mockShuffle(rightAttrs, dummyBuildRdd))
        } else {
          (mockShuffle(leftAttrs, dummyBuildRdd), NonSerializablePlan(sc, rightAttrs))
        }
        val join = GpuDriverlessBroadcastHashJoinExec(
          Seq(lk), Seq(rk), Inner, side, cond, l, r, fallbackBroadcast)
        checkRdd[GpuDriverlessBroadcastJoinRDD[_, _, _]](join.internalDoExecuteColumnar())
      }
    }

    val shuffledCases = Seq(
      (Inner, GpuBuildRight, None), (Inner, GpuBuildLeft, Some(joinCond)),
      (LeftOuter, GpuBuildRight, Some(joinCond)), (RightOuter, GpuBuildLeft, None),
      (FullOuter, GpuBuildRight, Some(joinCond)), (LeftSemi, GpuBuildRight, None),
      (LeftAnti, GpuBuildRight, Some(joinCond)), (ExistenceJoin(existsAttr), GpuBuildRight, None))
    for ((jt, side, cond) <- shuffledCases; sp <- Seq(false, true)) {
      withConf(subPart = Some(sp)) { conf =>
        val join = GpuShuffledHashJoinExec(Seq(lk), Seq(rk), jt, side, cond,
          NonSerializablePlan(sc, leftAttrs), NonSerializablePlan(sc, rightAttrs),
          CoalesceReadOption(conf), isSkewJoin = false)(Seq(lk), Seq(rk))
        checkRdd[ZippedPartitionsRDD2[_, _, _]](join.internalDoExecuteColumnar())
      }
    }
  }
}
