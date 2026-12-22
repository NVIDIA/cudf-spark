/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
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

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm._
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitSpillableInHalfByRows, withRetry}
import com.nvidia.spark.rapids.jni.JSONUtils
import com.nvidia.spark.rapids.shims.ShimExpression

import org.apache.spark.sql.catalyst.analysis.TypeCheckResult
import org.apache.spark.sql.catalyst.expressions.{Expression, JsonTuple}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{StringType, StructField, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

case class GpuJsonTuple(children: Seq[Expression]) extends GpuJsonTupleBase {
  override protected def numFields: Int = children.length - 1

  override protected def fieldNames(batch: ColumnarBatch): Seq[Option[String]] =
    children.tail.map { field =>
      withResourceIfAllowed(field.columnarEvalAny(batch)) {
        case scalar: GpuScalar =>
          if (scalar.isValid) Some(scalar.getBase.getJavaString) else None
        case _ => throw new UnsupportedOperationException("JSON field must be a scalar value")
      }
    }
}

// Only project the JSON column. Literal names go directly to the named-field JNI API,
// including names which cannot be represented as JSONPaths.
case class GpuNativeJsonTuple(json: Expression, names: Seq[Option[String]])
    extends GpuJsonTupleBase {
  override def children: Seq[Expression] = Seq(json)
  override protected def numFields: Int = names.length
  override protected def fieldNames(batch: ColumnarBatch): Seq[Option[String]] = names
}

sealed trait GpuJsonTupleBase extends GpuGenerator with ShimExpression {
  protected def numFields: Int
  protected def fieldNames(batch: ColumnarBatch): Seq[Option[String]]

  override def nullable: Boolean = false // a row is always returned

  override def elementSchema: StructType = StructType((0 until numFields).map { idx =>
    StructField(s"c$idx", StringType, nullable = true)
  })

  override def prettyName: String = "json_tuple"

  override def checkInputDataTypes(): TypeCheckResult = {
    if (numFields < 1) {
      TypeCheckResult.TypeCheckFailure(
        s"$prettyName has wrong number of arguments: expected > 1, but found ${numFields + 1}"
      )
    } else if (children.forall(child => child.dataType == StringType)) {
      TypeCheckResult.TypeCheckSuccess
    } else {
      TypeCheckResult.TypeCheckFailure(s"$prettyName only supports string type input")
    }
  }

  override def generate(
      inputBatches: Iterator[SpillableColumnarBatch],
      generatorOffset: Int,
      outer: Boolean): Iterator[ColumnarBatch] = {

    val conf = SQLConf.get
    val targetBatchSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)

    withRetry(inputBatches, splitSpillableInHalfByRows) { attempt =>
      withResource(attempt.getColumnarBatch()) { inputBatch =>
        val json = inputBatch.column(generatorOffset).asInstanceOf[GpuColumnVector].getBase

        val fieldInstructions = fieldNames(inputBatch).map { name =>
          name.map(n => Array(new JSONUtils.PathInstructionJni(
            JSONUtils.PathInstructionType.NAMED, n, -1)))
        }

        // A null field name never matches, including when the JSON contains an empty key.
        val validFieldIndices = fieldInstructions.indices.filter(fieldInstructions(_).isDefined)
        val validPaths: java.util.List[java.util.List[JSONUtils.PathInstructionJni]] =
          java.util.Arrays.asList(fieldInstructions.flatten.map { arr =>
            java.util.Arrays.asList(arr: _*)
          }: _*)

        var validPathsIndex = 0
        withResource(new Array[ColumnVector](fieldInstructions.length)) { fieldColumns =>
          if (!validPaths.isEmpty) {
            // A parallel override of -1 uses automatically calculated parallelism.
            withResource(JSONUtils.getJsonObjectMultiplePaths(
                json, validPaths, 4 * targetBatchSize, -1,
                JSONUtils.NamedFieldMatchPolicy.LAST_NON_NULL)) { chunkedResult =>
              chunkedResult.foreach { cr =>
                fieldColumns(validFieldIndices(validPathsIndex)) = cr.incRefCount()
                validPathsIndex += 1
              }
            }
          }

          val nullFieldIndices = fieldInstructions.indices.filter(fieldInstructions(_).isEmpty)
          if (nullFieldIndices.nonEmpty) {
            val nullCol = withResource(GpuScalar.from(null, StringType)) { scalar =>
              ColumnVector.fromScalar(scalar, inputBatch.numRows())
            }
            withResource(nullCol) { _ =>
              nullFieldIndices.foreach { idx =>
                fieldColumns(idx) = nullCol.incRefCount()
              }
            }
          }

          val output = new Array[org.apache.spark.sql.vectorized.ColumnVector](
            generatorOffset + numFields)
          closeOnExcept(output) { cols =>
            (0 until generatorOffset).foreach { i =>
              cols(i) = inputBatch.column(i).asInstanceOf[GpuColumnVector].incRefCount
            }
            fieldColumns.indices.foreach { i =>
              cols(generatorOffset + i) = GpuColumnVector.from(fieldColumns(i), StringType)
                .incRefCount
            }
            new ColumnarBatch(cols, inputBatch.numRows())
          }
        }
      }
    }
  }

  override def inputSplitIndices(inputBatch: ColumnarBatch,
      generatorOffset: Int,
      outer: Boolean,
      targetSizeBytes: Long,
      maxRows: Int = Int.MaxValue): Array[Int] = {

    val inputRows = inputBatch.numRows
    // if the number of input rows is 1 or less, cannot split
    if (inputRows <= 1) return Array()

    val outputRows = inputRows
    val json = inputBatch.column(generatorOffset).asInstanceOf[GpuColumnVector].getBase

    // we know we are going to output at most this much
    val estimatedOutputSizeBytes = (json.getDeviceMemorySize * numFields).toDouble

    val numSplitsForTargetSize =
      math.min(inputRows, math.ceil(estimatedOutputSizeBytes / targetSizeBytes).toInt)
    val splitIndices =
      GpuBatchUtils.generateSplitIndices(inputRows, numSplitsForTargetSize).distinct

    // how many splits will we need to keep the output rows under max value
    val numSplitsForTargetRow = math.ceil(outputRows / maxRows).toInt

    // If the number of splits needed to keep the row limits for cuDF is higher than
    // the splits we found by size, we need to use the row-based splits.
    // Note, given skewed input, we could be left with batches split at bad places,
    // e.g. all of the non nulls are in a single split. So we may need to re-split
    // that row-based slice using the size approach.
    if (numSplitsForTargetRow > splitIndices.length) {
      GpuBatchUtils.generateSplitIndices(inputRows, numSplitsForTargetRow)
    } else {
      splitIndices
    }
  }
}

case class GpuJsonTupleMeta(
    jsonTuple: JsonTuple,
    override val conf: RapidsConf,
    parentMeta: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends GeneratorExprMeta[JsonTuple](jsonTuple, conf, parentMeta, rule) {

  override def tagExprForGpu(): Unit = {
    if (childExprs.length >= 50) {
      // If the number of field parameters is too large, fall back to CPU to avoid
      // potential performance problems.
      willNotWorkOnGpu("JsonTuple with large number of fields is not supported on GPU")
    }
  }

  override def convertToGpuImpl(): GpuExpression =
    GpuNativeExpressionPlanner.wrapGenerator(GpuJsonTuple(childExprs.map(_.convertToGpu())), conf)
}
