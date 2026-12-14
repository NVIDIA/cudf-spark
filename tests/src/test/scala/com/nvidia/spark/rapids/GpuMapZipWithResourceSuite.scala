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

import scala.collection.JavaConverters._

import ai.rapids.cudf.{HostColumnVector, Rmm}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.{GpuRetryOOM, RmmSpark}

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, AttributeSeq, Expression, ExprId}
import org.apache.spark.sql.rapids.GpuAdd
import org.apache.spark.sql.types.{DataType, IntegerType, MapType, Metadata}
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}

/**
 * Pass-through unary expression that counts how many times it is columnar evaluated.
 * The counter is a constructor argument so it survives expression rewrites during bind.
 * Must be a top-level class: Spark rebuilds expressions reflectively and cannot
 * supply the outer instance of an inner class.
 */
private[rapids] case class CountingExpr(child: Expression, counter: AtomicInteger)
    extends GpuUnaryExpression {
  override def dataType: DataType = child.dataType
  override def nullable: Boolean = child.nullable
  override protected def doColumnar(input: GpuColumnVector): ai.rapids.cudf.ColumnVector =
    input.getBase.incRefCount()
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector = {
    counter.incrementAndGet()
    super.columnarEval(batch)
  }
}

private[rapids] case class ThrowingExpr() extends GpuLeafExpression {
  override def dataType: DataType = IntegerType
  override def nullable: Boolean = true
  override def columnarEval(batch: ColumnarBatch): GpuColumnVector =
    throw new RuntimeException("intentional lambda failure")
}

class GpuMapZipWithResourceSuite extends RmmSparkRetrySuiteBase {

  private val intMapType = MapType(IntegerType, IntegerType, valueContainsNull = true)

  private def mapAttr(name: String, exprId: Int) =
    AttributeReference(name, intMapType, nullable = true, Metadata.empty)(ExprId(exprId), Seq.empty)

  /**
   * Builds a device map column (LIST of STRUCT<key, value>) from per-row entry lists.
   * A null row produces a null map; an empty Seq produces an empty (non-null) map.
   */
  private def intMapColumn(rows: Seq[Seq[(Any, Any)]]): ai.rapids.cudf.ColumnVector = {
    val hostType = GpuColumnVector.convertFrom(intMapType, true)
    val javaRows = rows.map { row =>
      if (row == null) {
        null.asInstanceOf[java.util.List[HostColumnVector.StructData]]
      } else {
        row.map { entry =>
          new HostColumnVector.StructData(
            Int.box(entry._1.asInstanceOf[Int]),
            if (entry._2 == null) null
            else Int.box(entry._2.asInstanceOf[Int]))
        }.asJava
      }
    }
    ai.rapids.cudf.ColumnVector.fromLists(hostType, javaRows: _*)
  }

  private def intColumn(values: Int*): ai.rapids.cudf.ColumnVector =
    ai.rapids.cudf.ColumnVector.fromInts(values: _*)

  private def gpuIntColumn(values: Int*): GpuColumnVector =
    GpuColumnVector.from(intColumn(values: _*), IntegerType)

  private def gpuMapColumn(rows: Seq[Seq[(Any, Any)]]): GpuColumnVector =
    GpuColumnVector.from(intMapColumn(rows), intMapType)

  private val unevenRows1 = Seq(
    Seq((1, 10)),
    Seq((10, 1), (20, 2), (30, 3), (40, 4), (50, 5)),
    Seq.empty,
    null)

  private val unevenRows2 = Seq(
    Seq((1, 100)),
    Seq((50, 50), (30, 30), (10, 10), (60, 60), (20, 20)),
    Seq((7, 70)),
    Seq((8, 80)))

  /** (k, v1, v2) -> v1 : keeps only the left map's values, null where absent. */
  private def leftValueLambda(): GpuLambdaFunction = {
    val kVar  = GpuNamedLambdaVariable("k", IntegerType, nullable = true, ExprId(101))
    val v1Var = GpuNamedLambdaVariable("v1", IntegerType, nullable = true, ExprId(102))
    val v2Var = GpuNamedLambdaVariable("v2", IntegerType, nullable = true, ExprId(103))
    GpuLambdaFunction(v1Var, Seq(kVar, v1Var, v2Var))
  }

  /**
   * Asserts the exact zipped map contents: zipped keys are map1 keys first then
   * map2-only keys; a null expected row means the output map must be null.
   */
  private def assertMapIntResult(
      result: GpuColumnVector,
      expected: Seq[Seq[(Int, Option[Int])]]): Unit = {
    withResource(result.copyToHost()) { host =>
      expected.zipWithIndex.foreach { case (exp, row) =>
        if (exp == null) {
          assert(host.isNullAt(row), s"row $row should be null")
        } else {
          assert(!host.isNullAt(row), s"row $row should not be null")
          val map = host.getMap(row)
          assertResult(exp.size)(map.numElements())
          val keys   = map.keyArray()
          val values = map.valueArray()
          exp.zipWithIndex.foreach { case ((k, v), i) =>
            assertResult(k)(keys.getInt(i))
            v match {
              case Some(x) =>
                assert(!values.isNullAt(i), s"row $row key $k value should not be null")
                assertResult(x)(values.getInt(i))
              case None =>
                assert(values.isNullAt(i), s"row $row key $k value should be null")
            }
          }
        }
      }
    }
  }

  /**
   * Sweeps OOM injection across every GPU allocation performed by
   * `bound.columnarEval(batch)` and asserts RMM returns to its baseline after each
   * attempt, proving no resource allocated before the failure leaks.
   */
  private def assertNoLeaksOnAllocationFailure(
      bound: GpuExpression,
      batch: ColumnarBatch): Unit = {
    val before = Rmm.getTotalBytesAllocated
    val maxSkips = 1000
    var skip = 0
    var injected = 0
    var completed = false
    while (!completed && skip < maxSkips) {
      RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
        RmmSpark.OomInjectionType.GPU.ordinal, skip)
      try {
        withResource(bound.columnarEval(batch)) { _ =>
          completed = true
        }
      } catch {
        case _: GpuRetryOOM =>
          injected += 1
      } finally {
        RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 0)
      }
      assert(Rmm.getTotalBytesAllocated == before,
        s"leaked at skip=$skip: before=$before after=${Rmm.getTotalBytesAllocated}")
      skip += 1
    }
    assert(completed, s"columnarEval did not complete within $maxSkips OOM-injection steps")
    assert(injected > 0, "expected at least one GPU allocation failure to be injected")
  }

  test("map_zip_with evaluates each argument once and releases all resources") {
    val leftCounter  = new AtomicInteger()
    val rightCounter = new AtomicInteger()
    val attr1 = mapAttr("m1", 1)
    val attr2 = mapAttr("m2", 2)
    val expr = GpuMapZipWith(
      CountingExpr(attr1, leftCounter),
      CountingExpr(attr2, rightCounter),
      leftValueLambda())
    val bound = expr.bind(AttributeSeq(Seq(attr1, attr2)))

    val before = Rmm.getTotalBytesAllocated
    withResource(new ColumnarBatch(Array[ColumnVector](
      gpuMapColumn(unevenRows1),
      gpuMapColumn(unevenRows2)), unevenRows1.size)) { batch =>
      withResource(bound.columnarEval(batch)) { result =>
        assertResult(1)(leftCounter.get())
        assertResult(1)(rightCounter.get())
        // (k, v1, v2) -> v1 : v1 is null for map2-only keys
        assertMapIntResult(result, Seq(
          Seq((1, Some(10))),
          Seq((10, Some(1)), (20, Some(2)), (30, Some(3)), (40, Some(4)), (50, Some(5)),
            (60, None)),
          Seq((7, None)),
          null))
      }
    }
    assert(Rmm.getTotalBytesAllocated == before,
      s"device allocations leaked: before=$before after=${Rmm.getTotalBytesAllocated}")
  }

  test("map_zip_with with outer column binding evaluates each argument once") {
    val leftCounter  = new AtomicInteger()
    val rightCounter = new AtomicInteger()
    val attr1 = mapAttr("m1", 1)
    val attr2 = mapAttr("m2", 2)
    val outerAttr = AttributeReference("c", IntegerType, nullable = true, Metadata.empty)(
      ExprId(3), Seq.empty)
    // (k, v1, v2) -> v1 + c
    val kVar  = GpuNamedLambdaVariable("k", IntegerType, nullable = true, ExprId(101))
    val v1Var = GpuNamedLambdaVariable("v1", IntegerType, nullable = true, ExprId(102))
    val v2Var = GpuNamedLambdaVariable("v2", IntegerType, nullable = true, ExprId(103))
    val lambda = GpuLambdaFunction(
      GpuAdd(v1Var, outerAttr, failOnError = false)(), Seq(kVar, v1Var, v2Var))
    val expr = GpuMapZipWith(
      CountingExpr(attr1, leftCounter),
      CountingExpr(attr2, rightCounter),
      lambda)
    val bound = expr.bind(AttributeSeq(Seq(attr1, attr2, outerAttr)))

    val before = Rmm.getTotalBytesAllocated
    withResource(new ColumnarBatch(Array[ColumnVector](
      gpuMapColumn(unevenRows1),
      gpuMapColumn(unevenRows2),
      gpuIntColumn(1, 2, 3, 4)), unevenRows1.size)) { batch =>
      withResource(bound.columnarEval(batch)) { result =>
        assertResult(1)(leftCounter.get())
        assertResult(1)(rightCounter.get())
        // v1 + c per exploded row; c is [1,2,3,4] per input row duplicated across entries
        assertMapIntResult(result, Seq(
          Seq((1, Some(11))),
          Seq((10, Some(3)), (20, Some(4)), (30, Some(5)), (40, Some(6)), (50, Some(7)),
            (60, None)),
          Seq((7, None)),
          null))
      }
    }
    assert(Rmm.getTotalBytesAllocated == before,
      s"device allocations leaked: before=$before after=${Rmm.getTotalBytesAllocated}")
  }

  test("map_zip_with releases all resources when the lambda throws") {
    val attr1 = mapAttr("m1", 1)
    val attr2 = mapAttr("m2", 2)
    val kVar  = GpuNamedLambdaVariable("k", IntegerType, nullable = true, ExprId(101))
    val v1Var = GpuNamedLambdaVariable("v1", IntegerType, nullable = true, ExprId(102))
    val v2Var = GpuNamedLambdaVariable("v2", IntegerType, nullable = true, ExprId(103))
    val lambda = GpuLambdaFunction(ThrowingExpr(), Seq(kVar, v1Var, v2Var))
    val expr = GpuMapZipWith(attr1, attr2, lambda)
    val bound = expr.bind(AttributeSeq(Seq(attr1, attr2)))

    val before = Rmm.getTotalBytesAllocated
    withResource(new ColumnarBatch(Array[ColumnVector](
      gpuMapColumn(unevenRows1),
      gpuMapColumn(unevenRows2)), unevenRows1.size)) { batch =>
      val error = intercept[RuntimeException] {
        withResource(bound.columnarEval(batch)) { _ =>
          fail("lambda should have thrown")
        }
      }
      assert(error.getMessage.contains("intentional lambda failure"))
    }
    assert(Rmm.getTotalBytesAllocated == before,
      s"device allocations leaked: before=$before after=${Rmm.getTotalBytesAllocated}")
  }

  test("map_zip_with releases all resources on allocation failure inside makeElementProjectBatch") {
    val attr1 = mapAttr("m1", 1)
    val attr2 = mapAttr("m2", 2)

    // No outer column: boundIntermediate is empty and the pass-through lambda only
    // increments refcounts, so injected failures cover makeElementProjectBatch,
    // extractExplodedColumns, and the final copyToColumnVector materialization.
    val noOuter = GpuMapZipWith(attr1, attr2, leftValueLambda())
      .bind(AttributeSeq(Seq(attr1, attr2)))

    // Outer column: boundIntermediate is non-empty and the lambda allocates on GPU
    // inside function.columnarEval (GpuAdd over the exploded outer column).
    val outerAttr = AttributeReference("c", IntegerType, nullable = true, Metadata.empty)(
      ExprId(3), Seq.empty)
    val kVar  = GpuNamedLambdaVariable("k", IntegerType, nullable = true, ExprId(101))
    val v1Var = GpuNamedLambdaVariable("v1", IntegerType, nullable = true, ExprId(102))
    val v2Var = GpuNamedLambdaVariable("v2", IntegerType, nullable = true, ExprId(103))
    val withOuter = GpuMapZipWith(
      attr1, attr2,
      GpuLambdaFunction(GpuAdd(v1Var, outerAttr, failOnError = false)(),
        Seq(kVar, v1Var, v2Var)))
      .bind(AttributeSeq(Seq(attr1, attr2, outerAttr)))

    withResource(new ColumnarBatch(Array[ColumnVector](
      gpuMapColumn(unevenRows1),
      gpuMapColumn(unevenRows2)), unevenRows1.size)) { batch =>
      assertNoLeaksOnAllocationFailure(noOuter, batch)
    }
    withResource(new ColumnarBatch(Array[ColumnVector](
      gpuMapColumn(unevenRows1),
      gpuMapColumn(unevenRows2),
      gpuIntColumn(1, 2, 3, 4)), unevenRows1.size)) { batch =>
      assertNoLeaksOnAllocationFailure(withOuter, batch)
    }
  }
}
