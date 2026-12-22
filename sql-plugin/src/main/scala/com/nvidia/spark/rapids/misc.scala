/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import com.nvidia.spark.rapids.jni.StringUtils

import org.apache.spark.sql.catalyst.expressions.{Expression, ExpressionWithRandomSeed, Uuid}
import org.apache.spark.sql.rapids.catalyst.expressions.GpuExpressionRetryable
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Returns a canonical 36-character UUID v4 string (e.g., `46707d92-02f4-4817-8116-a4c3b23e6266`).
 * Uses a stateless counter-based GPU PRNG (Philox4x32-10) keyed by
 * `(randomSeed + partitionIndex, rowOffset + i)` so repeated evaluations, task retries, and
 * split-retries produce the same sequence on GPU (SPARK-23599, SPARK-14393).
 */
case class GpuUuid(randomSeed: Long, doContextCheck: Boolean = false)
    extends GpuLeafExpression
    with ExpressionWithRandomSeed
    with GpuExpressionRetryable
    with GpuNondeterministic {

  override lazy val deterministic: Boolean = false
  override def foldable: Boolean = false
  override def dataType: DataType = StringType
  override def nullable: Boolean = false
  override def prettyName: String = "uuid"

  override def seedExpression: Expression = GpuLiteral(randomSeed, LongType)
  override def withNewSeed(seed: Long): GpuUuid = GpuUuid(seed, doContextCheck)
  // Added in Spark 4.1.0
  def withShiftedSeed(shift: Long): Expression = withNewSeed(randomSeed + shift)

  @transient private var partitionSeed: Long = _
  @transient private var rowOffset: Long = 0L
  @transient private var hasCheckpoint: Boolean = false
  @transient private var checkpointedRowOffset: Long = 0L

  override protected def initializeInternal(partitionIndex: Int): Unit = {
    // Seed with parent partition index for coalesce/union stability (SPARK-14393).
    partitionSeed = randomSeed + partitionIndex
    rowOffset = 0L
    hasCheckpoint = false
    checkpointedRowOffset = 0L
  }

  override def doColumnarEval(batch: ColumnarBatch): GpuColumnVector = {
    ensureInitialized()
    val numRows = batch.numRows()
    if (numRows == 0) {
      GpuColumnVector.fromNull(0, dataType)
    } else {
      val result = GpuColumnVector.from(
        StringUtils.randomUUIDsWithSeed(numRows, partitionSeed, rowOffset), dataType)
      rowOffset += numRows
      result
    }
  }

  override def doCheckpoint(): Unit = {
    ensureInitialized()
    checkpointedRowOffset = rowOffset
    hasCheckpoint = true
  }

  override def doRestore(): Unit = {
    assert(hasCheckpoint, "GpuUuid restore called without a prior checkpoint")
    rowOffset = checkpointedRowOffset
  }
}

class GpuUuidMeta(
    expr: Uuid,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends ExprMeta[Uuid](expr, conf, parent, rule) {

  override def tagExprForGpu(): Unit = {
    if (expr.randomSeed.isEmpty) {
      willNotWorkOnGpu("Uuid expression does not have a resolved random seed")
    }
  }

  override def convertToGpuImpl(): GpuExpression =
    GpuUuid(expr.randomSeed.get, conf.isRetryContextCheckEnabled)
}
