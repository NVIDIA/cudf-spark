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

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, ColumnView, VariantOperationResult}
import com.nvidia.spark.Retryable
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.GpuGetStructField
import org.apache.spark.sql.rapids.catalyst.expressions.{GpuExpressionCombiner,
  GpuExpressionEquals}
import org.apache.spark.sql.types.{StructField, StructType}

/**
 * Groups `GpuVariantGet`s that read the same Variant input. Each distinct one becomes a field of
 * one shared `GpuMultiVariantGet` and is replaced by a `GpuGetStructField` that reads that field.
 *
 * @param conf the conf of the query that the expressions belong to
 * @param canCombine whether cuDF Java has the multi-path extraction; without it a combiner equals
 *                   only itself, so nothing is combined
 */
class VariantGetCombiner(
    private val exp: GpuVariantGet,
    conf: SQLConf,
    private val canCombine: Boolean = GpuVariantGet.isVariantMultiFieldCudfAvailable)
  extends GpuExpressionCombiner {
  private val ordinals = mutable.LinkedHashMap.empty[GpuExpressionEquals, Int]
  addExpression(exp)

  override def toString: String = s"VariantGetCombiner $ordinals"

  override def hashCode: Int = if (canCombine) {
    "GpuVariantGet".hashCode + (exp.child.semanticHash() * 17)
  } else {
    System.identityHashCode(this)
  }

  override def equals(o: Any): Boolean = o match {
    case other: VariantGetCombiner =>
      (this eq other) ||
        (canCombine && other.canCombine && exp.child.semanticEquals(other.exp.child))
    case _ => false
  }

  override def addExpression(e: Expression): Unit =
    ordinals.getOrElseUpdate(GpuExpressionEquals(e), ordinals.size)

  override def useCount: Int = ordinals.size

  // Built on first use, after every expression has been added.
  private lazy val multiGet: GpuMultiVariantGet = {
    val input = GpuVariantGet.inputReference(exp.child)
    // A field keeps everything that its own evaluation depends on, such as the time zone and the
    // string to timestamp setting. Only its input is replaced, by the shared one.
    val gets = ordinals.keysIterator.map(_.e.asInstanceOf[GpuVariantGet].copy(child = input)).toList
    GpuMultiVariantGet(exp.child, gets)(
      RapidsConf.VARIANT_MULTI_FIELD_MAX_EXTRA_BYTES_PER_CALL.get(conf))
  }

  override def getReplacementExpression(e: Expression): Option[Expression] =
    ordinals.get(GpuExpressionEquals(e)).map { ordinal =>
      GpuGetStructField(multiGet, ordinal, Some(GpuMultiVariantGet.fieldName(ordinal)))
    }
}

/**
 * Evaluates several `try_variant_get`s of one Variant input into a struct with one field each.
 * Every distinct path is extracted once for decoding, in the cuDF calls that
 * `GpuVariantExtraction.CallPlanner` gives for `maxExtraBytesPerCall`, and each field is then
 * decoded as its own `GpuVariantGet` decodes it. A field that needs Spark semantics for some row is
 * evaluated through its own CPU bridge, while the others stay on the GPU.
 *
 * @param gets the extractions, whose child is a reference to the only column of their input
 */
case class GpuMultiVariantGet(child: Expression, gets: Seq[GpuVariantGet])(
    maxExtraBytesPerCall: Long)
  extends GpuUnaryExpression
  with Retryable
  with GpuMetricsInjectable {

  override def otherCopyArgs: Seq[AnyRef] = Seq(Long.box(maxExtraBytesPerCall))

  override lazy val dataType: StructType = StructType(gets.zipWithIndex.map { case (get, i) =>
    StructField(GpuMultiVariantGet.fieldName(i), get.dataType, get.nullable)
  })

  override def nullable: Boolean = false
  override def hasSideEffects: Boolean = true
  override def prettyName: String = "multi_variant_get"

  // The fields are not children, so the metrics have to be passed on to their CPU bridges.
  override def injectMetrics(metrics: Map[String, GpuMetric]): Unit =
    gets.foreach(_.injectMetrics(metrics))

  // What follows depends only on the fields, so a task computes it once and not for every batch.

  // `gets` for access by ordinal, which a list does not give in constant time.
  @transient private lazy val getsArray: Array[GpuVariantGet] = gets.toArray

  @transient private lazy val callPlanner =
    new GpuVariantExtraction.CallPlanner(gets.map(_.path).distinct)

  // The ordinals of the fields that read each distinct path.
  @transient private lazy val ordinalsByPath: Map[String, Seq[Int]] =
    getsArray.indices.groupBy(getsArray(_).path)

  override def doColumnar(input: GpuColumnVector): ColumnVector = {
    val fields = new Array[ColumnVector](getsArray.length)
    closeOnExcept(fields) { _ =>
      if (supportsLayout(input.getBase)) {
        decodeOnGpu(input.getBase, fields)
      }
      // Extraction and decoding temporaries are released before CPU conversion starts.
      fields.indices.foreach { i =>
        if (fields(i) == null) {
          fields(i) = getsArray(i).evaluateOnCpu(input)
        }
      }
    }
    withResource(fields) { _ =>
      ColumnVector.makeStruct(input.getRowCount, fields.toSeq: _*)
    }
  }

  /** Sets the element of `fields` for each field that needs no CPU evaluation. */
  private def decodeOnGpu(variant: ColumnView, fields: Array[ColumnVector]): Unit = {
    GpuVariantExtraction.withRawExtractions(variant, callPlanner, maxExtraBytesPerCall,
        extract) { extraction =>
      ordinalsByPath(extraction.path).foreach { i =>
        fields(i) = getsArray(i).decode(extraction).orNull
      }
    }
  }

  // Tests override these two, to see the native calls and to have a layout refused.
  private[rapids] def extract(
      cudfVariant: ColumnView,
      callPaths: Seq[String]): Array[VariantOperationResult] =
    GpuVariantExtraction.extractAll(cudfVariant, callPaths)

  private[rapids] def supportsLayout(variant: ColumnView): Boolean =
    GpuVariantExtraction.supportsLayout(variant)

  override def checkpoint(): Unit = ()

  override def restore(): Unit = ()
}

object GpuMultiVariantGet {
  def fieldName(ordinal: Int): String = s"_mvg_$ordinal"
}
