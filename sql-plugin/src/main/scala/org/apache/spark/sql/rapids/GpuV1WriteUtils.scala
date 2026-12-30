/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

package org.apache.spark.sql.rapids

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeSet, Expression, NamedExpression, SortOrder}
import org.apache.spark.sql.types.{DataType, StringType}

object GpuV1WriteUtils {

  /**
   * Check whether `outputOrdering` satisfies `requiredOrdering` for file writes, regardless of
   * sort direction or null ordering (matching Spark's `V1WritesUtils.isOrderingMatched`).
   */
  def isOrderingMatched(
      requiredOrdering: Seq[Expression],
      outputOrdering: Seq[SortOrder]): Boolean = {
    requiredOrdering.length <= outputOrdering.length &&
      requiredOrdering.zip(outputOrdering).forall {
        case (requiredOrder, childOutputOrder) =>
          childOutputOrder.satisfies(childOutputOrder.copy(child = requiredOrder))
      }
  }

  /**
   * Match elements of `requiredOrdering` in order against a prefix of `outputOrdering`.
   * On Spark versions with SPARK-53738, V1Writes eliminates foldable/constant expressions from
   * `requiredOrdering`, so the remaining non-foldable subsequence matches a prefix of the CPU
   * child's `outputOrdering`.
   */
  def matchedRequiredOrdering(
      requiredOrdering: Seq[Expression],
      outputOrdering: Seq[SortOrder]): Seq[Expression] = {
    val matched = scala.collection.mutable.ArrayBuffer.empty[Expression]
    var actualIdx = 0
    requiredOrdering.foreach { requiredOrder =>
      if (actualIdx < outputOrdering.length &&
          outputOrdering(actualIdx).satisfies(
            outputOrdering(actualIdx).copy(child = requiredOrder))) {
        matched += requiredOrder
        actualIdx += 1
      }
    }
    matched.toSeq
  }

  /** A function that converts the empty string to null for partition values. */
  case class GpuEmpty2Null(child: Expression) extends GpuUnaryExpression {
    override def nullable: Boolean = true

    override def doColumnar(input: GpuColumnVector): ColumnVector = {
      withResource(ColumnVector.fromStrings("")) { from =>
        withResource(ColumnVector.fromStrings(null)) { to =>
          input.getBase.findAndReplaceAll(from, to)
        }
      }
    }

    override def dataType: DataType = StringType
  }

  def convertGpuEmptyToNull(
      output: Seq[Attribute],
      partitionSet: AttributeSet): List[NamedExpression] = {
    var needConvert = false
    val projectList: List[NamedExpression] = output.map {
      case p if partitionSet.contains(p) && p.dataType == StringType && p.nullable =>
        needConvert = true
        GpuAlias(GpuEmpty2Null(p), p.name)()
      case other => other
    }.toList // Force list to avoid recursive Java serialization of lazy list Seq implementation

    if (needConvert) projectList else Nil
  }

  def hasGpuEmptyToNull(expressions: Seq[Expression]): Boolean = {
    expressions.exists(_.find(_.isInstanceOf[GpuEmpty2Null]).isDefined)
  }
}
