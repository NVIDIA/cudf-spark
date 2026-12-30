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
{"spark":["400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids

import java.util.Arrays

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, DType, HostColumnVector, Rmm}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.{GpuRetryOOM, RmmSpark}

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, AttributeSeq,
  BoundReference, ExprId, Literal}
import org.apache.spark.sql.catalyst.expressions.variant.VariantGet
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{DataType, IntegerType, StringType, VariantType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuMultiVariantGetRetrySuite extends RmmSparkRetrySuiteBase {
  private val NumRows = 500
  private val v = AttributeReference("v", VariantType)(ExprId(10))
  // Keys "id" and "s".
  private val metadata = Array[Byte](1, 2, 0, 2, 3, 'i'.toByte, 'd'.toByte, 's'.toByte)

  // A different string for every row, and a number in every second one.
  private def stringValue(i: Int): String = if (i % 2 == 0) i.toString else s"r$i"

  // {"id": i % 100, "s": stringValue(i)}
  private def row(i: Int): Array[Byte] = {
    val s = stringValue(i).getBytes("UTF-8")
    Array[Byte](2, 2, 0, 1, 0, 2, (3 + s.length).toByte, 12, (i % 100).toByte,
      ((s.length << 2) | 1).toByte) ++ s
  }

  private val byteListType = new HostColumnVector.ListType(
    true, new HostColumnVector.BasicType(false, DType.UINT8))

  private def byteLists(rows: Seq[Array[Byte]]): ColumnVector =
    ColumnVector.fromLists(byteListType, rows.map(b => Arrays.asList(b.map(Byte.box): _*)): _*)

  private def newSpillable(): SpillableColumnarBatch = {
    val rows = (0 until NumRows).map(row)
    val variant = withResource(byteLists(rows)) { values =>
      withResource(byteLists(rows.map(_ => metadata))) { metas =>
        ColumnVector.makeStruct(NumRows, values, metas)
      }
    }
    val batch = new ColumnarBatch(Array(new GpuColumnVector(VariantType, variant)), NumRows)
    SpillableColumnarBatch(batch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
  }

  private def get(path: String, dt: DataType): GpuVariantGet = {
    val cpu = VariantGet(BoundReference(0, VariantType, nullable = true), Literal(path), dt,
      failOnError = false, timeZoneId = Some("UTC"))
    GpuVariantGet(v, path, dt, cpu)
  }

  // "$.s" as an int needs the CPU bridge for every batch.
  private def exprs: Seq[GpuExpression] = Seq(
    GpuAlias(get("$.id", IntegerType), "id")(),
    GpuAlias(get("$.s", StringType), "s")(),
    GpuAlias(get("$.s", IntegerType), "s_int")())

  private def bind(): GpuTieredProject = {
    val tiered = GpuBindReferences.bindGpuReferencesTieredNoMetrics(exprs, AttributeSeq(Seq(v)),
      new SQLConf)
    assert(tiered.exprTiers.flatten.exists(_.find(_.isInstanceOf[GpuMultiVariantGet]).isDefined))
    assert(tiered.areAllRetryable)
    tiered
  }

  private def assertExpected(cb: ColumnarBatch): Unit = {
    assert(cb.numRows() == NumRows)
    def host[T](col: Int)(f: HostColumnVector => T): T =
      withResource(cb.column(col).asInstanceOf[GpuColumnVector].getBase.copyToHost())(f)
    host(0)(h => (0 until NumRows).foreach(i => assert(!h.isNull(i) && h.getInt(i) == i % 100)))
    host(1)(h => (0 until NumRows).foreach { i =>
      assert(!h.isNull(i) && h.getJavaString(i) == stringValue(i))
    })
    host(2)(h => (0 until NumRows).foreach { i =>
      assert(h.isNull(i) == (i % 2 == 1) && (h.isNull(i) || h.getInt(i) == i))
    })
  }

  /** Checks the result and that nothing leaks, and returns whether the injected OOM was hit. */
  private def assertRetries(
      tiered: GpuTieredProject)(injectOom: => Unit)(retries: => Int): Boolean = {
    val before = Rmm.getTotalBytesAllocated
    val sb = newSpillable()
    val result = try {
      injectOom
      tiered.projectAndCloseWithRetrySingleBatch(sb)
    } finally {
      clearInjectedOom()
    }
    withResource(result)(assertExpected)
    assert(Rmm.getTotalBytesAllocated == before)
    retries > 0
  }

  /** Runs `body` with an OOM at each of its allocations in turn, until none is left. */
  private def forEachAllocation(step: Int = 1)(body: Int => Boolean): Int = {
    val end = Iterator.from(0, step).takeWhile(_ < 2000).find(skip => !body(skip))
    assert(end.isDefined, "the injected OOMs never ended")
    end.get
  }

  private def forceRetryOom(skip: Int): Unit =
    RmmSpark.forceRetryOOM(RmmSpark.getCurrentThreadId, 1,
      RmmSpark.OomInjectionType.GPU.ordinal, skip)

  // An injection that found no allocation must not hit a later one.
  private def clearInjectedOom(): Unit = {
    val (threadId, gpu) = (RmmSpark.getCurrentThreadId, RmmSpark.OomInjectionType.GPU.ordinal)
    RmmSpark.forceRetryOOM(threadId, 0, gpu, 0)
    RmmSpark.forceSplitAndRetryOOM(threadId, 0, gpu, 0)
  }

  test("combined extractions give the same result after an OOM at any allocation") {
    val tiered = bind()
    val end = forEachAllocation() { skip =>
      withClue(s"skip=$skip") {
        assertRetries(tiered)(forceRetryOom(skip))(RmmSpark.getAndResetNumRetryThrow(1))
      }
    }
    assert(end > 0)
  }

  test("combined extractions give the same result after a split and retry") {
    val tiered = bind()
    val end = forEachAllocation(step = 5) { skip =>
      withClue(s"skip=$skip") {
        assertRetries(tiered) {
          RmmSpark.forceSplitAndRetryOOM(RmmSpark.getCurrentThreadId, 1,
            RmmSpark.OomInjectionType.GPU.ordinal, skip)
        }(RmmSpark.getAndResetNumSplitRetryThrow(1))
      }
    }
    assert(end > 0)
  }

  test("an OOM in any stage of a combined extraction releases everything") {
    val gets = Seq(("$.id", IntegerType), ("$.s", StringType), ("$.s", IntegerType)).map {
      case (path, dt) => get(path, dt)
    }
    val input = GpuVariantGet.inputReference(v)
    // The method that marks each stage in the stack trace. The bridge converts $.s to an integer.
    val stages = Seq("extractAll", "decodeVariantField", "evaluateOnCpu", "makeStruct")
    // One call for both paths, and one call for each.
    Seq(Long.MaxValue, 0L).foreach { maxExtraBytes =>
      val multi = GpuMultiVariantGet(input, gets)(maxExtraBytes)
      withResource(newSpillable()) { sb =>
        withResource(sb.getColumnarBatch()) { batch =>
          val seen = mutable.LinkedHashSet[String]()
          forEachAllocation() { skip =>
            withClue(s"maxExtraBytes=$maxExtraBytes skip=$skip") {
              val before = Rmm.getTotalBytesAllocated
              forceRetryOom(skip)
              val oom = try {
                withResource(multi.columnarEval(batch))(_ => ())
                None
              } catch {
                case e: GpuRetryOOM => Some(e)
              } finally {
                clearInjectedOom()
              }
              assert(Rmm.getTotalBytesAllocated == before)
              oom.foreach { e =>
                val methods = e.getStackTrace.map(_.getMethodName)
                val stage = stages.find(s => methods.exists(_.contains(s)))
                assert(stage.isDefined, methods.mkString(", "))
                seen += stage.get
              }
              oom.isDefined
            }
          }
          assert(seen.toSeq == stages)
        }
      }
    }
  }

  test("paths extracted by one native call share its allocations") {
    val paths = Seq("$.id", "$.s", "$.a", "$.b", "$.c", "$.d")
    withResource(newSpillable()) { sb =>
      withResource(sb.getColumnarBatch()) { batch =>
        val variant = batch.column(0).asInstanceOf[GpuColumnVector].getBase
        val planner = new GpuVariantExtraction.CallPlanner(paths)
        def allocations(maxExtraBytes: Long): Int = forEachAllocation() { skip =>
          forceRetryOom(skip)
          try {
            GpuVariantExtraction.withRawExtractions(variant, planner, maxExtraBytes)(_ => ())
            false
          } catch {
            case _: GpuRetryOOM => true
          } finally {
            clearInjectedOom()
          }
        }
        val oneCall = allocations(Long.MaxValue)
        val callPerPath = allocations(0)
        assert(oneCall < callPerPath, s"$oneCall allocations, $callPerPath with a call per path")
      }
    }
  }
}
