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

package com.nvidia.spark.rapids.delta

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector, NvtxColor, Scalar, Table}
import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.AssertUtils.assertInTests
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion

import org.apache.spark.TaskContext
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeSet, Expression}
import org.apache.spark.sql.catalyst.plans.logical.{LogicalPlan, UnaryNode}
import org.apache.spark.sql.execution.{SparkPlan, SparkStrategy, UnaryExecNode}
import org.apache.spark.sql.rapids.catalyst.expressions.GpuExpressionRetryable
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

object RapidsProcessDeltaMergeJoinStrategy extends SparkStrategy {
  override def apply(plan: LogicalPlan): Seq[SparkPlan] = plan match {
    case p: RapidsProcessDeltaMergeJoin =>
      Seq(RapidsProcessDeltaMergeJoinExec(
        planLater(p.child),
        p.output,
        targetRowHasNoMatch = p.targetRowHasNoMatch,
        sourceRowHasNoMatch = p.sourceRowHasNoMatch,
        matchedConditions = p.matchedConditions,
        matchedOutputs = p.matchedOutputs,
        notMatchedConditions = p.notMatchedConditions,
        notMatchedOutputs = p.notMatchedOutputs,
        notMatchedBySourceConditions = p.notMatchedBySourceConditions,
        notMatchedBySourceOutputs = p.notMatchedBySourceOutputs,
        noopCopyOutput = p.noopCopyOutput,
        deleteRowOutput = p.deleteRowOutput,
        rowDroppedColumnIndex = p.rowDroppedColumnIndex))
    case _ => Nil
  }
}

case class RapidsProcessDeltaMergeJoin(
    child: LogicalPlan,
    override val output: Seq[Attribute],
    targetRowHasNoMatch: Expression,
    sourceRowHasNoMatch: Expression,
    matchedConditions: Seq[Expression],
    matchedOutputs: Seq[Seq[Seq[Expression]]],
    notMatchedConditions: Seq[Expression],
    notMatchedOutputs: Seq[Seq[Seq[Expression]]],
    notMatchedBySourceConditions: Seq[Expression],
    notMatchedBySourceOutputs: Seq[Seq[Seq[Expression]]],
    noopCopyOutput: Seq[Expression],
    deleteRowOutput: Seq[Expression],
    // Position of the row-dropped control column in every projected output row. When None, the
    // column is located by its name in `output`, falling back to the position after `output`.
    rowDroppedColumnIndex: Option[Int] = None) extends UnaryNode {

  @transient
  override lazy val references: AttributeSet = inputSet

  override protected def withNewChildInternal(newChild: LogicalPlan): LogicalPlan = {
    copy(child = newChild)
  }
}

case class RapidsProcessDeltaMergeJoinExec(
    child: SparkPlan,
    override val output: Seq[Attribute],
    targetRowHasNoMatch: Expression,
    sourceRowHasNoMatch: Expression,
    matchedConditions: Seq[Expression],
    matchedOutputs: Seq[Seq[Seq[Expression]]],
    notMatchedBySourceConditions: Seq[Expression],
    notMatchedBySourceOutputs: Seq[Seq[Seq[Expression]]],
    notMatchedConditions: Seq[Expression],
    notMatchedOutputs: Seq[Seq[Seq[Expression]]],
    noopCopyOutput: Seq[Expression],
    deleteRowOutput: Seq[Expression],
    rowDroppedColumnIndex: Option[Int] = None) extends UnaryExecNode {

  override protected def doExecute(): RDD[InternalRow] = {
    throw new IllegalStateException("Should have been replaced by a GpuRapidsProcessMergeJoinExec")
  }

  override protected def withNewChildInternal(newChild: SparkPlan): SparkPlan = {
    copy(child = newChild)
  }
}

class RapidsProcessDeltaMergeJoinMeta(
    p: RapidsProcessDeltaMergeJoinExec,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
    extends SparkPlanMeta[RapidsProcessDeltaMergeJoinExec](p, conf, parent, rule) {

  // handling child expressions manually since they're grouped into separate sequences
  override val childExprs: Seq[BaseExprMeta[_]] = Seq.empty

  override def convertToGpu(): GpuExec = {
    GpuRapidsProcessDeltaMergeJoinExec(
      childPlans.head.convertIfNeeded(),
      p.output,
      targetRowHasNoMatch = convertExprToGpu(p.targetRowHasNoMatch),
      sourceRowHasNoMatch = convertExprToGpu(p.sourceRowHasNoMatch),
      matchedConditions = p.matchedConditions.map(convertExprToGpu),
      matchedOutputs = p.matchedOutputs.map(_.map(_.map(convertExprToGpu))),
      notMatchedConditions = p.notMatchedConditions.map(convertExprToGpu),
      notMatchedOutputs = p.notMatchedOutputs.map(_.map(_.map(convertExprToGpu))),
      notMatchedBySourceConditions = p.notMatchedBySourceConditions.map(convertExprToGpu),
      notMatchedBySourceOutputs = p.notMatchedBySourceOutputs.map(_.map(_.map(convertExprToGpu))),
      noopCopyOutput = p.noopCopyOutput.map(convertExprToGpu),
      deleteRowOutput = p.deleteRowOutput.map(convertExprToGpu),
      rowDroppedColumnIndex = p.rowDroppedColumnIndex)
  }

  private def convertExprToGpu(e: Expression): Expression = {
    val meta = GpuOverrides.wrapExpr(e, conf, None)
    meta.tagForGpu()
    assertInTests(meta.canExprTreeBeReplaced, meta.toString)
    meta.convertToGpu()
  }
}

object GpuDeltaMergeConstants {
  val ROW_DROPPED_COL = "_row_dropped_"
}

case class GpuRapidsProcessDeltaMergeJoinExec(
    child: SparkPlan,
    override val output: Seq[Attribute],
    targetRowHasNoMatch: Expression,
    sourceRowHasNoMatch: Expression,
    matchedConditions: Seq[Expression],
    matchedOutputs: Seq[Seq[Seq[Expression]]],
    notMatchedConditions: Seq[Expression],
    notMatchedOutputs: Seq[Seq[Seq[Expression]]],
    notMatchedBySourceConditions: Seq[Expression],
    notMatchedBySourceOutputs: Seq[Seq[Seq[Expression]]],
    noopCopyOutput: Seq[Expression],
    deleteRowOutput: Seq[Expression],
    rowDroppedColumnIndex: Option[Int] = None) extends UnaryExecNode with GpuExec {
  require(matchedConditions.length == matchedOutputs.length)
  require(notMatchedConditions.length == notMatchedOutputs.length)
  require(notMatchedBySourceConditions.length == notMatchedBySourceOutputs.length)

  private lazy val inputTypes: Array[DataType] = GpuColumnVector.extractTypes(child.schema)
  private lazy val outputExprs: Seq[GpuBoundReference] = output.zipWithIndex.map {
    case (attr, idx) =>
      GpuBoundReference(idx, attr.dataType, attr.nullable)(attr.exprId, attr.name)
  }
  private lazy val boundTargetRowHasNoMatch = bindForGpu(targetRowHasNoMatch)
  private lazy val boundSourceRowHasNoMatch = bindForGpu(sourceRowHasNoMatch)
  private lazy val boundMatchedConditions = matchedConditions.map(bindForGpu)
  private lazy val boundMatchedOutputs = matchedOutputs.map(_.map(_.map(bindForGpu)))
  private lazy val boundNotMatchedConditions = notMatchedConditions.map(bindForGpu)
  private lazy val boundNotMatchedOutputs = notMatchedOutputs.map(_.map(_.map(bindForGpu)))
  private lazy val boundNotMatchedBySourceConditions =
    notMatchedBySourceConditions.map(bindForGpu)
  private lazy val boundNotMatchedBySourceOutputs =
    notMatchedBySourceOutputs.map(_.map(_.map(bindForGpu)))
  private lazy val boundNoopCopyOutput = noopCopyOutput.map(bindForGpu)
  private lazy val boundDeleteRowOutput = deleteRowOutput.map(bindForGpu)

  override lazy val additionalMetrics: Map[String, GpuMetric] = {
    import GpuMetric._
    Map(OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY))
  }

  private def bindForGpu(e: Expression): GpuExpression = {
    GpuBindReferences.bindGpuReference(e, child.output, allMetrics)
  }

  override protected def doExecute(): RDD[InternalRow] = {
    throw new IllegalStateException("Row-based execution should not occur for this class")
  }

  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val localInputTypes = inputTypes
    val localOutput = output
    val localOutputExprs = outputExprs
    val localTargetRowHasNoMatch = boundTargetRowHasNoMatch
    val localSourceRowHasNoMatch = boundSourceRowHasNoMatch
    val localMatchedConditions = boundMatchedConditions
    val localMatchedOutputs = boundMatchedOutputs
    val localNotMatchedConditions = boundNotMatchedConditions
    val localNotMatchedOutputs = boundNotMatchedOutputs
    val localNotMatchedBySourceConditions = boundNotMatchedBySourceConditions
    val localNotMatchedBySourceOutputs = boundNotMatchedBySourceOutputs
    val localNoopCopyOutput = boundNoopCopyOutput
    val localDeleteRowOutput = boundDeleteRowOutput
    val localRowDroppedColumnIndex = rowDroppedColumnIndex
    child.executeColumnar().mapPartitionsWithIndex { (partIndex, iter) =>
      val mergeIter = new GpuRapidsProcessDeltaMergeJoinIterator(
        iter = iter,
        inputTypes = localInputTypes,
        output = localOutput,
        outputExprs = localOutputExprs,
        targetRowHasNoMatch = localTargetRowHasNoMatch,
        sourceRowHasNoMatch = localSourceRowHasNoMatch,
        matchedConditions = localMatchedConditions,
        matchedOutputs = localMatchedOutputs,
        notMatchedConditions = localNotMatchedConditions,
        notMatchedOutputs = localNotMatchedOutputs,
        notMatchedBySourceConditions = localNotMatchedBySourceConditions,
        notMatchedBySourceOutputs = localNotMatchedBySourceOutputs,
        noopCopyOutput = localNoopCopyOutput,
        deleteRowOutput = localDeleteRowOutput,
        metrics = allMetrics,
        rowDroppedColumnIndex = localRowDroppedColumnIndex)
      mergeIter.initializeNondeterministic(partIndex)
      mergeIter
    }
  }

  override protected def withNewChildInternal(newChild: SparkPlan): SparkPlan = {
    copy(child = newChild)
  }
}

class GpuRapidsProcessDeltaMergeJoinIterator(
    iter: Iterator[ColumnarBatch],
    inputTypes: Array[DataType],
    output: Seq[Attribute],
    outputExprs: Seq[GpuExpression],
    targetRowHasNoMatch: GpuExpression,
    sourceRowHasNoMatch: GpuExpression,
    matchedConditions: Seq[GpuExpression],
    matchedOutputs: Seq[Seq[Seq[GpuExpression]]],
    notMatchedConditions: Seq[GpuExpression],
    notMatchedOutputs: Seq[Seq[Seq[GpuExpression]]],
    notMatchedBySourceConditions: Seq[GpuExpression],
    notMatchedBySourceOutputs: Seq[Seq[Seq[GpuExpression]]],
    noopCopyOutput: Seq[GpuExpression],
    deleteRowOutput: Seq[GpuExpression],
    metrics: Map[String, GpuMetric],
    rowDroppedColumnIndex: Option[Int] = None)
    extends Iterator[ColumnarBatch] with AutoCloseable {

  private[this] val intermediateTypes: Array[DataType] = noopCopyOutput.map(_.dataType).toArray
  private[this] val allExprs: Seq[Expression] =
    outputExprs ++ Seq(targetRowHasNoMatch, sourceRowHasNoMatch) ++
      matchedConditions ++ matchedOutputs.flatten.flatten ++
      notMatchedConditions ++ notMatchedOutputs.flatten.flatten ++
      notMatchedBySourceConditions ++ notMatchedBySourceOutputs.flatten.flatten ++
      noopCopyOutput ++ deleteRowOutput
  private[this] val retryables = GpuExpressionsUtils.collectRetryables(allExprs)
  private[this] var nextBatch: Option[ColumnarBatch] = None
  private[this] val opTime = metrics.getOrElse(GpuMetric.OP_TIME_LEGACY, NoopMetric)
  private[this] val numOutputRows = metrics.getOrElse(GpuMetric.NUM_OUTPUT_ROWS, NoopMetric)
  // Whether a piece of the current batch may hold rows that ROW_DROPPED_COL drops. Without the
  // column's position every piece is assumed to. processSingleBatch resets it for each batch and
  // projectOutput sets it when it keeps a piece whose rows may be dropped.
  private[this] var dropFilterNeeded = true

  // Don't install the callback if in a unit test
  Option(TaskContext.get()).foreach { tc =>
    onTaskCompletion(tc) {
      close()
    }
  }

  def initializeNondeterministic(partIndex: Int): Unit = {
    GpuNondeterministic.initializeAll(allExprs, partIndex)
  }

  override def hasNext: Boolean = {
    nextBatch = nextBatch.orElse(processNextBatch())
    nextBatch.isDefined
  }

  override def next(): ColumnarBatch = {
    if (!hasNext) {
      throw new NoSuchElementException("no more batches")
    }
    val result = nextBatch.get
    nextBatch = None
    result
  }

  override def close(): Unit = {
    nextBatch.foreach(_.close())
    nextBatch = None
  }

  private def processNextBatch(): Option[ColumnarBatch] = {
    while (iter.hasNext) {
        val input = iter.next()
        val batch = withResource(new NvtxWithMetrics("process merge", NvtxColor.CYAN, opTime)) {
          _ => GpuExpressionRetryable.withNoRetryContext(retryables) {
            processSingleBatch(input)
          }
        }
      if (batch.numRows > 0) {
        numOutputRows += batch.numRows
        return Some(batch)
      } else {
        batch.close()
      }
    }
    None
  }

  // The value of an output's ROW_DROPPED_COL when it is a literal and the command gave its
  // position.
  private def rowDroppedLiteral(exprs: Seq[Expression]): Option[Boolean] =
    rowDroppedColumnIndex.flatMap { i =>
      exprs.lift(i).collect {
        case GpuLiteral(dropped: java.lang.Boolean, _) => dropped.booleanValue
      }
    }

  /**
   * Projects one clause output onto the rows that take it. When the output drops every row, the
   * rows are neither built nor kept, so they need no filtering later. Only the control columns
   * after ROW_DROPPED_COL are evaluated then, for their row-count metric, unless they are all
   * literals, which count nothing.
   */
  private def projectOutput(
      batch: ColumnarBatch,
      exprs: Seq[Expression],
      results: ArrayBuffer[ColumnarBatch]): Unit = {
    rowDroppedLiteral(exprs) match {
      case Some(true) =>
        val controls = exprs.drop(rowDroppedColumnIndex.get + 1)
        if (!controls.forall(_.isInstanceOf[GpuLiteral])) {
          withResource(GpuProjectExec.project(batch, controls))(_ => ())
        }
      case dropped =>
        results.append(GpuProjectExec.project(batch, exprs))
        if (!dropped.contains(false)) {
          dropFilterNeeded = true
        }
    }
  }

  private def processSingleBatch(input: ColumnarBatch): ColumnarBatch = {
    dropFilterNeeded = rowDroppedColumnIndex.isEmpty
    val (targetNoMatchBatch, targetMatchBatch) =
      splitBatchAndClose(input, inputTypes, targetRowHasNoMatch)
    // Target rows without a source match are handled by the NOT MATCHED BY SOURCE clauses.
    // A target row that satisfies none of the clause conditions is copied unchanged.
    val targetNotMatchedBatches = closeOnExcept(targetMatchBatch) { _ =>
      processProjectionSeries(targetNoMatchBatch,
        notMatchedBySourceConditions, notMatchedBySourceOutputs, noopCopyOutput)
    }
    val bigTable = withResource(targetNotMatchedBatches) { _ =>
      val (sourceNoMatchBatch, sourceMatchBatch) =
        splitBatchAndClose(targetMatchBatch, inputTypes, sourceRowHasNoMatch)
      val sourceNotMatchedBatches = closeOnExcept(sourceMatchBatch) { _ =>
        processProjectionSeries(sourceNoMatchBatch,
          notMatchedConditions, notMatchedOutputs, deleteRowOutput)
      }
      withResource(sourceNotMatchedBatches) { _ =>
        val sourceMatchedBatches = processProjectionSeries(sourceMatchBatch,
          matchedConditions, matchedOutputs, noopCopyOutput)
        withResource(sourceMatchedBatches) { _ =>
          val allBatches = targetNotMatchedBatches ++ sourceNotMatchedBatches ++
            sourceMatchedBatches
          // annoyingly Table.concatenate does not gracefully handle the degenerate cases
          if (allBatches.isEmpty) {
            // every projection series skips empty inputs, so an empty input batch ends up here
            withResource(GpuColumnVector.emptyBatchFromTypes(intermediateTypes)) { emptyBatch =>
              GpuColumnVector.from(emptyBatch)
            }
          } else if (allBatches.size == 1) {
            GpuColumnVector.from(allBatches.head)
          } else {
            withResource(allBatches.safeMap(GpuColumnVector.from)) { allTables =>
              Table.concatenate(allTables: _*)
            }
          }
        }
      }
    }
    val shouldNotDeleteBatch = withResource(bigTable) { _ =>
      if (!dropFilterNeeded) {
        // Every kept piece writes all of its rows.
        GpuColumnVector.from(bigTable, intermediateTypes)
      } else {
        filterDroppedRows(bigTable)
      }
    }
    GpuProjectExec.projectAndClose(shouldNotDeleteBatch, outputExprs, NoopMetric)
  }

  private def filterDroppedRows(bigTable: Table): ColumnarBatch = {
    // The command that built the plan knows where the control column sits. Without that, if
    // ROW_DROPPED_COL is not in the output schema then CDC must be disabled and it's the column
    // after our output cols.
    val shouldDeleteColumnIndex = rowDroppedColumnIndex.getOrElse {
      output.zipWithIndex.find(_._1.name == GpuDeltaMergeConstants.ROW_DROPPED_COL).map(_._2)
          .getOrElse(output.size)
    }
    val shouldDeleteColumn = bigTable.getColumn(shouldDeleteColumnIndex)
    withResource(shouldDeleteColumn.not()) { notDeleteColumn =>
      withResource(bigTable.filter(notDeleteColumn)) { notDeleteTable =>
        GpuColumnVector.from(notDeleteTable, intermediateTypes)
      }
    }
  }

  private def processProjectionSeries(
      input: ColumnarBatch,
      conditions: Seq[Expression],
      outputs: Seq[Seq[Seq[Expression]]],
      default: Seq[Expression]): Seq[ColumnarBatch] = {
    closeOnExcept(new ArrayBuffer[ColumnarBatch]) { results =>
      var leftOverBatch = input
      conditions.zip(outputs).foreach { case (condition, output) =>
        if (leftOverBatch.numRows() > 0) {
          // splitBatchAndClose closes the batch it is given, so only the not-matched remainder
          // is still open if a projection below throws
          val (matchBatch, notMatchBatch) =
            splitBatchAndClose(leftOverBatch, inputTypes, condition)
          leftOverBatch = notMatchBatch
          closeOnExcept(notMatchBatch) { _ =>
            withResource(matchBatch) { _ =>
              output.foreach(exprs => projectOutput(matchBatch, exprs, results))
            }
          }
        }
      }
      withResource(leftOverBatch) { _ =>
        if (leftOverBatch.numRows() > 0) {
          projectOutput(leftOverBatch, default, results)
        }
      }
      results.toSeq
    }
  }

  private def splitBatchAndClose(
      input: ColumnarBatch,
      inputTypes: Array[DataType],
      predicate: Expression): (ColumnarBatch, ColumnarBatch) = {
    withResource(input) { _ =>
      predicate match {
        // A literal condition sends the whole batch to one side: nothing to evaluate or copy.
        // A NULL literal is not a java.lang.Boolean, so it is evaluated like any condition.
        case GpuLiteral(matches: java.lang.Boolean, _) =>
          wholeBatchTo(matched = matches.booleanValue, input, inputTypes)
        // An empty batch: both sides are empty, so the condition need not be evaluated.
        case _ if input.numRows() == 0 =>
          wholeBatchTo(matched = true, input, inputTypes)
        case _ =>
          splitByPredicate(input, inputTypes, predicate)
      }
    }
  }

  /** The batch on one side of a split and an empty batch on the other. */
  private def wholeBatchTo(
      matched: Boolean,
      input: ColumnarBatch,
      inputTypes: Array[DataType]): (ColumnarBatch, ColumnarBatch) = {
    val whole = GpuColumnVector.incRefCounts(input)
    closeOnExcept(whole) { _ =>
      val empty = GpuColumnVector.emptyBatchFromTypes(inputTypes)
      if (matched) (whole, empty) else (empty, whole)
    }
  }

  private def splitByPredicate(
      input: ColumnarBatch,
      inputTypes: Array[DataType],
      predicate: Expression): (ColumnarBatch, ColumnarBatch) = {
    // A clause condition that evaluates to NULL is false in SQL: the row moves on to the
    // next clause or to the default output. cuDF's filter drops rows whose mask is NULL, and
    // NOT NULL is NULL, so without this both halves would lose the row.
    val predCol = withResource(predicate.columnarEval(input)) { evaluated =>
      nullsAsFalse(evaluated.getBase)
    }
    withResource(predCol) { _ =>
      // No row or every row matches when every row of the batch has a match, or when a
      // condition holds for every row that reaches it, which is common. Reducing the mask finds
      // these cases, so the whole batch goes to one side without filtering or copying it. No
      // row matching is checked first: it is the usual result of the no-match checks.
      if (!anyTrue(predCol)) {
        wholeBatchTo(matched = false, input, inputTypes)
      } else if (allTrue(predCol)) {
        wholeBatchTo(matched = true, input, inputTypes)
      } else {
        withResource(GpuColumnVector.from(input)) { inTable =>
          val matchedBatch = withResource(inTable.filter(predCol)) { matchedTable =>
            GpuColumnVector.from(matchedTable, inputTypes)
          }
          closeOnExcept(matchedBatch) { _ =>
            val notMatchedBatch = withResource(predCol.not()) { notPredCol =>
              withResource(inTable.filter(notPredCol)) { notMatchedTable =>
                GpuColumnVector.from(notMatchedTable, inputTypes)
              }
            }
            (matchedBatch, notMatchedBatch)
          }
        }
      }
    }
  }

  // The masks have no nulls (see nullsAsFalse), and the batches reaching them are not empty.
  private def allTrue(mask: ColumnVector): Boolean =
    withResource(mask.all()) { all => all.isValid && all.getBoolean }

  private def anyTrue(mask: ColumnVector): Boolean =
    withResource(mask.any()) { any => any.isValid && any.getBoolean }

  private def nullsAsFalse(mask: ColumnVector): ColumnVector = {
    if (mask.hasNulls) {
      withResource(Scalar.fromBool(false)) { falseScalar =>
        mask.replaceNulls(falseScalar)
      }
    } else {
      mask.incRefCount()
    }
  }
}
