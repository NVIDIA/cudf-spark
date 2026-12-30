/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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
{"spark":["350","400","420"],"carryForward":"all"}
{"spark":["400db173","410db183"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package com.nvidia.spark.rapids.shims

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf
import ai.rapids.cudf.GroupByOptions
import com.nvidia.spark.rapids.{BaseExprMeta, BatchesToCoalesce, CloseableBufferedIterator, ConcatAndConsumeAll, DataFromReplacementRule, GpuBindReferences, GpuBoundReference, GpuColumnVector, GpuExec, GpuExpression, GpuMetric, GpuOverrides, GpuProjectExec, GpuSorter, NoopMetric, RapidsConf, RapidsMeta, SparkPlanMeta, SpillableColumnarBatch, SpillPriorities}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric.{DEBUG_LEVEL, DESCRIPTION_PARTIAL_PASS_THROUGH_BATCHES, DESCRIPTION_SORT_TIME, MODERATE_LEVEL, PARTIAL_PASS_THROUGH_BATCHES, SORT_TIME}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.{splitSpillableInHalfByRows, withRetry, withRetryNoSplit}
import com.nvidia.spark.rapids.window.{GpuDenseRank, GpuRank, GpuRowNumber}

import org.apache.spark.internal.Logging
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Alias, And, Ascending, Attribute, AttributeReference, DenseRank, EqualTo, Expression, GreaterThan, GreaterThanOrEqual, LessThan, LessThanOrEqual, Literal, NamedExpression, Rank, RowNumber, SortOrder, WindowExpression, WindowSpecDefinition}
import org.apache.spark.sql.catalyst.plans.physical.Partitioning
import org.apache.spark.sql.execution.{FilterExec, SortExec, SparkPlan}
import org.apache.spark.sql.execution.window.{Final, Partial, WindowExec, WindowGroupLimitExec, WindowGroupLimitMode}
import org.apache.spark.sql.vectorized.ColumnarBatch

sealed trait RankFunctionType
case object RankFunction extends RankFunctionType
case object DenseRankFunction extends RankFunctionType
case object RowNumberFunction extends RankFunctionType

class GpuWindowGroupLimitExecMeta(limitExec: WindowGroupLimitExec,
                                  conf: RapidsConf,
                                  parent: Option[RapidsMeta[_, _, _]],
                                  rule: DataFromReplacementRule)
    extends SparkPlanMeta[WindowGroupLimitExec](limitExec, conf, parent, rule) {

  private val partitionSpec: Seq[BaseExprMeta[Expression]] =
    limitExec.partitionSpec.map(GpuOverrides.wrapExpr(_, conf, Some(this)))

  private val orderSpec: Seq[BaseExprMeta[SortOrder]] =
    limitExec.orderSpec.map(GpuOverrides.wrapExpr(_, conf, Some(this)))

  private val rankFunction = GpuOverrides.wrapExpr(limitExec.rankLikeFunction, conf, Some(this))

  private val optimizePartial = limitExec.mode == Partial && conf.isPartialWindowGroupLimitEnabled
  private val windowOrder = limitExec.partitionSpec.map(SortOrder(_, Ascending)) ++
    limitExec.orderSpec

  override def tagPlanForGpu(): Unit = {
    wrapped.rankLikeFunction match {
      case DenseRank(_) =>
      case Rank(_) =>
      case RowNumber() =>
      case _ => willNotWorkOnGpu("Only rank, dense_rank and row_number are " +
                                 "currently supported for window group limits")
    }

    val childSatisfiesWindowOrder =
      SortOrder.orderingSatisfies(wrapped.child.outputOrdering, windowOrder)
    wrapped.mode match {
      case Partial if optimizePartial && canThisBeReplaced =>
        val child = childPlans.head
        // Only undo the matching local sort, not a global sort or a stronger ordering.
        child.wrapped match {
          case s: SortExec if !s.global && s.sortOrder == windowOrder && child.canThisBeReplaced =>
            child.shouldBeRemoved("Partial WindowGroupLimit sorts candidates on the GPU")
          case _ =>
        }
      case Partial if !childSatisfiesWindowOrder =>
        willNotWorkOnGpu(
          "Partial WindowGroupLimit requires sorted child input when partial sort is disabled")
      case Partial =>
      case Final if !childSatisfiesWindowOrder =>
        willNotWorkOnGpu("Final WindowGroupLimit requires sorted child input")
      case Final =>
        // Check if this Final limit is redundant because it will be followed by
        // a WindowExec + FilterExec that does the same work
        if (conf.isWindowGroupLimitOptEnabled && isFinalLimitRedundant) {
          shouldBeRemoved("redundant Final WindowGroupLimit: subsequent WindowExec and " +
            "FilterExec will perform the same rank computation and filtering")
        }
      case _ => willNotWorkOnGpu("Unsupported WindowGroupLimitMode: " +
                                 s"${wrapped.mode.getClass.getName}")
    }
  }

  /**
   * Helper method to check if two sequences of expressions are semantically equal.
   */
  private def specsMatchSemantically[T <: Expression](
      left: Seq[T],
      right: Seq[T]): Boolean = {
    left.length == right.length &&
    left.zip(right).forall { case (l, r) => l.semanticEquals(r) }
  }

  /**
   * Helper method to find a parent plan of a specific type in the plan hierarchy.
   */
  private def findParentOfType[T <: SparkPlan : Manifest]: Option[T] = {
    parent.flatMap { p =>
      p.wrapped match {
        case plan: T => Some(plan)
        case _ => None
      }
    }
  }

  /**
   * Helper method to find a grandparent plan of a specific type in the plan hierarchy.
   */
  private def findGrandparentOfType[T <: SparkPlan : Manifest]: Option[T] = {
    parent.flatMap(_.parent).flatMap { gp =>
      gp.wrapped match {
        case plan: T => Some(plan)
        case _ => None
      }
    }
  }

  /**
   * Checks if both partition and order specs match semantically.
   */
  private def specsMatchCompletely(windowExec: WindowExec): Boolean = {
    specsMatchSemantically(windowExec.partitionSpec, limitExec.partitionSpec) &&
    specsMatchSemantically(windowExec.orderSpec, limitExec.orderSpec)
  }

  /**
   * Checks if this Final WindowGroupLimitExec is redundant.
   *
   * The Final limit is redundant when:
   * 1. The parent is a WindowExec that computes the same rank function with same specs
   * 2. The grandparent is a FilterExec that filters on the rank result
   *
   * When both conditions are met, the WindowExec + FilterExec will do the same
   * rank computation and filtering that this Final limit would do, making this
   * operator a no-op that we can skip.
   */
  private def isFinalLimitRedundant: Boolean = {
    findParentOfType[WindowExec] match {
      case Some(windowExec) => checkWindowExecRedundancy(windowExec)
      case None => false
    }
  }

  /**
   * Checks if the given WindowExec makes this Final limit redundant.
   * This is broken out as a separate method for clarity and to allow early returns.
   */
  private def checkWindowExecRedundancy(windowExec: WindowExec): Boolean = {
    // Check if WindowExec has matching partition and order specs
    if (!specsMatchCompletely(windowExec)) {
      return false
    }

    // Find the matching rank expression once and cache it
    val matchingRankExprOpt = findMatchingRankExpression(windowExec)
    if (matchingRankExprOpt.isEmpty) {
      return false
    }

    // Check if grandparent is a FilterExec
    val grandparentFilterOpt = findGrandparentOfType[FilterExec]
    if (grandparentFilterOpt.isEmpty) {
      return false
    }

    // For the optimization to be safe, we need a FilterExec as grandparent
    // The filter should reference the rank output and enforce the limit
    val (rankExprId, _) = matchingRankExprOpt.get
    WindowGroupLimitFilterMatcher.filterIsAtLeastAsRestrictive(
      grandparentFilterOpt.get.condition, rankExprId, limitExec.limit)
  }

  /**
   * Finds a window expression in the WindowExec that matches the rank function
   * in this WindowGroupLimitExec.
   *
   * Uses reflection to access WindowExec's window expressions because different Spark
   * versions use different method names:
   * - Apache Spark versions (3.5.0, 4.0.0, etc.) use `windowExpression`
   * - Databricks runtimes use `projectList`
   *
   * This shim covers both Apache Spark and Databricks versions, so reflection is
   * necessary to handle both cases. This follows the same pattern as
   * GpuWindowExecMeta.getWindowExpression.
   *
   * @return Option of (expression id, rank function type) if found
   */
  private def findMatchingRankExpression(windowExec: WindowExec): 
      Option[(Long, Expression)] = {
    // Get window expressions from WindowExec via reflection
    val windowExprs = try {
      // Apache Spark versions use windowExpression
      val method = windowExec.getClass.getMethod("windowExpression")
      method.invoke(windowExec).asInstanceOf[Seq[NamedExpression]]
    } catch {
      case _: NoSuchMethodException =>
        try {
          // Databricks versions use projectList
          val method = windowExec.getClass.getMethod("projectList")
          method.invoke(windowExec).asInstanceOf[Seq[NamedExpression]]
        } catch {
          case _: NoSuchMethodException => return None
        }
    }

    // Find window expression with matching rank function
    windowExprs.collectFirst {
      case alias @ Alias(WindowExpression(rankFunc, spec: WindowSpecDefinition), _)
          if matchesRankFunction(rankFunc) && matchesWindowSpec(spec) =>
        (alias.exprId.id, rankFunc)
    }
  }

  /**
   * Checks if the given expression matches the rank function type in this limit.
   */
  private def matchesRankFunction(expr: Expression): Boolean = {
    (expr, limitExec.rankLikeFunction) match {
      case (_: Rank, _: Rank) => true
      case (_: DenseRank, _: DenseRank) => true
      case (_: RowNumber, _: RowNumber) => true
      case _ => false
    }
  }

  /**
   * Checks if the window spec matches the partition and order specs of this limit.
   */
  private def matchesWindowSpec(spec: WindowSpecDefinition): Boolean = {
    specsMatchSemantically(spec.partitionSpec, limitExec.partitionSpec) &&
    specsMatchSemantically(spec.orderSpec, limitExec.orderSpec)
  }

  override def convertToGpu(): GpuExec = {
    GpuWindowGroupLimitExec(partitionSpec.map(_.convertToGpu()),
                            orderSpec.map(_.convertToGpu().asInstanceOf[SortOrder]),
                            rankFunction.convertToGpu(),
                            limitExec.limit,
                            limitExec.mode,
                            childPlans.head.convertIfNeeded())(windowOrder, optimizePartial)
  }
}

class GpuWindowGroupLimitingIterator(input: Iterator[ColumnarBatch],
                                     boundPartitionSpec: Seq[GpuExpression],
                                     boundOrderSpec: Seq[SortOrder],
                                     rankFunction: RankFunctionType,
                                     limit: Int,
                                     numOutputBatches: GpuMetric,
                                     numOutputRows: GpuMetric,
                                     partialBudget: Option[Long] = None,
                                     sorter: Option[GpuSorter] = None,
                                     sortTime: GpuMetric = NoopMetric,
                                     passThroughBatches: GpuMetric = NoopMetric)
  extends Iterator[ColumnarBatch]
  with Logging {

  private var pieces: Iterator[ColumnarBatch] = Iterator.empty
  private val bufferedInput = new CloseableBufferedIterator(input.map(spillable))
  private var peeked = false
  private var inputRows = 0L
  private var emittedRows = 0L
  private var passThrough = false
  private val skipReductionRatio = 0.90

  override def hasNext: Boolean = pieces.hasNext || bufferedInput.hasNext

  private val partByPositions: Array[Int] =
    boundPartitionSpec.map {
      _.asInstanceOf[GpuBoundReference].ordinal
    }.toArray
  private val sortColumns: Seq[Expression] = boundOrderSpec.map {
    _.child
  }

  private def spillable(cb: ColumnarBatch): SpillableColumnarBatch =
    closeOnExcept(cb)(SpillableColumnarBatch(_, SpillPriorities.ACTIVE_BATCHING_PRIORITY))

  private def splitInput(work: BatchesToCoalesce): Seq[BatchesToCoalesce] = {
    if (work.batches.length == 1) {
      splitSpillableInHalfByRows(work.batches.head).map(b => BatchesToCoalesce(Array(b)))
    } else {
      closeOnExcept(work) { _ =>
        val (left, right) = work.batches.splitAt(work.batches.length / 2)
        Seq(BatchesToCoalesce(left), BatchesToCoalesce(right))
      }
    }
  }

  private def nextPiece(staging: ArrayBuffer[SpillableColumnarBatch]): ColumnarBatch = {
    if (!pieces.hasNext) {
      pieces = withRetry(BatchesToCoalesce(staging.toArray), splitInput _) { attempt =>
        val types = attempt.batches.head.dataTypes
        val combined = ConcatAndConsumeAll.buildNonEmptyBatchFromTypes(
          attempt.batches.safeMap(_.getColumnarBatch()), types)
        val sorted = sorter match {
          case Some(s) => withResource(combined)(s.fullySortBatch(_, sortTime))
          case None => combined
        }
        withResource(sorted) { inputCB =>
          val filterMap = withResource(calculateRank(rankFunction, inputCB)) { ranks =>
            withResource(cudf.Scalar.fromInt(limit)) { limitScalar =>
              // For a query with `WHERE rank < n`, the limit passed to the exec
              // is `n - 1`.  The comparison should be `LESS_EQUAL`.
              ranks.binaryOp(cudf.BinaryOp.LESS_EQUAL, limitScalar, cudf.DType.BOOL8)
            }
          }
          withResource(filterMap) { _ =>
            withResource(GpuColumnVector.from(inputCB)) { inputTable =>
              withResource(inputTable.filter(filterMap)) {
                GpuColumnVector.from(_, types)
              }
            }
          }
        }
      }
      staging.clear() // The retry iterator owns the batches, including pending splits.
    }
    pieces.next()
  }

  private def nextPartial(budget: Long): ColumnarBatch = {
    withResource(ArrayBuffer.empty[SpillableColumnarBatch]) { staging =>
      var directFlush: Option[ColumnarBatch] = None
      var carry = true
      while (carry) {
        val carried = staging.headOption.fold(0L)(_.sizeInBytes)
        var bytes = carried
        var rows = staging.headOption.fold(0L)(_.numRows().toLong)
        def fits: Boolean = {
          val batch = bufferedInput.head
          peeked = true
          bytes + batch.sizeInBytes <= budget && rows + batch.numRows() <= Int.MaxValue
        }
        val initialSize = staging.size
        // Always take the first batch, even if oversized. Keep the lookahead spillable.
        while (!pieces.hasNext && (staging.isEmpty || bytes < budget) &&
            bufferedInput.hasNext && (staging.isEmpty || fits)) {
          val batch = bufferedInput.next()
          peeked = false
          staging += batch
          bytes += batch.sizeInBytes
          rows += batch.numRows()
          inputRows += batch.numRows()
        }
        // If nothing fits beside the carried winners, flush them without another sort.
        carry = staging.size > initialSize || pieces.hasNext
        if (carry) {
          val piece = nextPiece(staging)
          closeOnExcept(piece) { _ =>
            // Charge each re-sort to fresh input, even when ragged batches leave unused space.
            val winners = GpuColumnVector.getTotalDeviceMemoryUsed(piece)
            carry = !pieces.hasNext && winners < budget / 2 && winners <= bytes - carried
            if (carry) {
              staging += spillable(piece)
            } else {
              directFlush = Some(piece)
            }
          }
        }
      }
      val out = directFlush.getOrElse {
        withRetryNoSplit[ColumnarBatch](staging.head.getColumnarBatch())
      }
      closeOnExcept(out) { cb =>
        emittedRows += cb.numRows()
        passThrough = !pieces.hasNext && emittedRows > inputRows * skipReductionRatio
        cb
      }
    }
  }

  override def next(): ColumnarBatch = {

    if (!hasNext) {
      throw new NoSuchElementException()
    }

    val result = if (passThrough && peeked) {
      peeked = false
      val cb = withRetryNoSplit(bufferedInput.next())(_.getColumnarBatch())
      passThroughBatches += 1
      cb
    } else if (passThrough) {
      val cb = input.next()
      passThroughBatches += 1
      cb
    } else {
      partialBudget.fold {
        if (pieces.hasNext) pieces.next() else nextPiece(ArrayBuffer(bufferedInput.next()))
      }(nextPartial)
    }
    // Count every piece, including the later pieces of a split batch
    numOutputBatches += 1
    numOutputRows += result.numRows()
    result
  }

  private def hasGroupingColumns: Boolean = partByPositions.nonEmpty

  private def getRankFunction(rankFunctionType: RankFunctionType) = {
    rankFunctionType match {
      case RankFunction => GpuRank(sortColumns)
      case DenseRankFunction => GpuDenseRank(sortColumns)
      case RowNumberFunction => GpuRowNumber
      case _ => throw new IllegalArgumentException("Unexpected ranking function")
    }
  }

  private def calculateRank(rankFunctionType: RankFunctionType,
                            inputCB: ColumnarBatch): cudf.ColumnVector = {
    if (hasGroupingColumns) {
      calculateRankWithGroupByScan(rankFunctionType, inputCB)
    }
    else {
      calculateRankWithScan(rankFunctionType, inputCB)
    }
  }

  private def extractSortColumn(inputCB: ColumnarBatch, sortColumnProjection: Seq[Expression]) =
    withResource(GpuProjectExec.project(inputCB, sortColumnProjection)) {
      sortColumnCB =>
        withResource(GpuColumnVector.from(sortColumnCB)) { sortColumnTable =>
          require(sortColumnTable.getNumberOfColumns == 1,
            "Expected single (consolidated) sort-by column.")
          sortColumnTable.getColumn(0).incRefCount()
        }
    }

  private def calculateRankWithGroupByScan(rankFunctionType: RankFunctionType,
                                           inputCB: ColumnarBatch): cudf.ColumnVector = {
    // For multiple order-by columns order-by columns, the group-scan's input projection
    // is a single STRUCT column (containing the order-by columns as members).
    val rankFunction = getRankFunction(rankFunctionType)
    val sortColumnProjection = rankFunction.groupByScanInputProjection(isRunningBatched = false)

    // Append the projected sort-column to the end of the input table.
    val gbyScanInputTable = withResource(GpuColumnVector.from(inputCB)) { inputTable =>
      withResource(extractSortColumn(inputCB, sortColumnProjection)) { sortColumn =>
        val columnsWithSortByAdded = Range(0, inputTable.getNumberOfColumns).map {
          inputTable.getColumn
        }.toArray :+ sortColumn
        new cudf.Table(columnsWithSortByAdded: _*)
      }
    }

    // Now, perform groupBy-scan:
    val sortColumnIndex = gbyScanInputTable.getNumberOfColumns - 1 // Last column.
    val gbyScanAggregation = rankFunction.groupByScanAggregation(isRunningBatched = false).head.agg
    val sortedGroupByOptions = GroupByOptions.builder().withKeysSorted(true).build
    withResource(gbyScanInputTable) { _ =>
      withResource(gbyScanInputTable.groupBy(sortedGroupByOptions, partByPositions: _*)
        .scan(gbyScanAggregation.onColumn(sortColumnIndex))) { gbyScanOutput =>
        // The last column should be the grouped ranks.
        gbyScanOutput.getColumn(gbyScanOutput.getNumberOfColumns - 1).incRefCount()
      }
    }
  }

  private def calculateRankWithScan(rankFunctionType: RankFunctionType,
                                    inputCB: ColumnarBatch): cudf.ColumnVector = {

    // For multiple order-by columns order-by columns, the group-scan's input projection
    // is a single STRUCT column (containing the order-by columns as members).
    val rankFunction = getRankFunction(rankFunctionType)
    val sortColumnProjection = rankFunction.scanInputProjection(isRunningBatched = false)
    val scanAggregation = rankFunction.scanAggregation(isRunningBatched = false).head.agg
    withResource(extractSortColumn(inputCB, sortColumnProjection)) { sortColumn =>
      sortColumn.scan(scanAggregation, cudf.ScanType.INCLUSIVE,
                      cudf.NullPolicy.INCLUDE)
    }
  }
}

/**
 * Analog of o.a.s.s.e.window.WindowGroupLimitExec.  Responsible for top-k limit push-down,
 * for queries that contain boolean filter predicates on the result of ranking window functions
 * such as `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()`.
 *
 * @see <a href="https://issues.apache.org/jira/browse/SPARK-37099">SPARK-37099</a>
 *
 * Consider this query:
 * <pre>{@code
 * SELECT * FROM (
 *   SELECT *, RANK() OVER (PARTITION BY a ORDER BY b) rnk
 *   FROM input_table
 * ) WHERE rnk < 5;
 * }</pre>
 *
 * This translates to the following plan:
 * <pre>
 * == Physical Plan ==
 * *(3) Filter (rnk#22 < 5)
 *      +- Window [rank(b#1) windowspecdefinition(a#0L, b#1 ASC NULLS FIRST,
 *                                                specifiedwindowframe(RowFrame,
                                                    unboundedpreceding$(),
 *                                                  currentrow$())) AS rnk#22],
 *                [a#0L],
 *                [b#1 ASC NULLS FIRST]
 *         +- WindowGroupLimit [a#0L], [b#1 ASC NULLS FIRST], rank(b#1), 4, Final
 *            +- *(2) Sort [a#0L ASC NULLS FIRST, b#1 ASC NULLS FIRST], false, 0
 *               +- Exchange hashpartitioning(a#0L, 1), ENSURE_REQUIREMENTS, [plan_id=113]
 *                  +- WindowGroupLimit [a#0L], [b#1 ASC NULLS FIRST], rank(b#1), 4, Partial
 *                     +- *(1) Sort [a#0L ASC NULLS FIRST, b#1 ASC NULLS FIRST], false, 0
 *                        +- *(1) ColumnarToRow
 *                           +- FileScan parquet [a#0L,b#1,c#2L] ...
 * </pre>
 *
 * WindowGroupLimitExec works by using an appropriate row-wise iterator to go row-by-row, keeping
 * track of the current rank, and skipping over the rows that do not satisfy the rank predicate
 * (i.e. "< 5").
 *
 * GpuWindowGroupLimitExec differs slightly from Apache Spark in that it cannot go row-by-row.
 * Instead, it calculates the ranks for all the rows in the column, together, and then filters out
 * any that do not satisfy the predicate.
 *
 * The performance speedup comes from two sources:
 * 1. Preventing `WindowGroupLimit` from falling off the GPU, thereby eliminating *two*
 *    row-column-row transpose operations.
 * 2. Basic rank computations via cudf.ColumnVector scan operations, which tend to be fast.
 *
 * Partial can discard rows outside the first K ranks in any subset: adding more rows cannot
 * improve their rank. Keep all ties for rank and dense_rank, even if that exceeds K rows.
 * The downstream window and filter enforce the exact limit across flushes and partitions.
 */
case class GpuWindowGroupLimitExec(
    gpuPartitionSpec: Seq[Expression],
    gpuOrderSpec: Seq[SortOrder],
    rankLikeFunction: Expression,
    limit: Int,
    mode: WindowGroupLimitMode,
    child: SparkPlan)(
    windowOrder: Seq[SortOrder],
    optimizePartial: Boolean) extends ShimUnaryExecNode with GpuExec {

  override def otherCopyArgs: Seq[AnyRef] = Seq(windowOrder, Boolean.box(optimizePartial))

  override def output: Seq[Attribute] = child.output

  override def requiredChildOrdering: Seq[Seq[SortOrder]] =
    if (optimizePartial) Seq(Nil) else Seq(windowOrder)

  override def outputOrdering: Seq[SortOrder] =
    if (optimizePartial) Nil else child.outputOrdering

  override def outputPartitioning: Partitioning = child.outputPartitioning

  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    SORT_TIME -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_SORT_TIME),
    PARTIAL_PASS_THROUGH_BATCHES ->
      createMetric(DEBUG_LEVEL, DESCRIPTION_PARTIAL_PASS_THROUGH_BATCHES))

  private[rapids] def partialSorter: Option[GpuSorter] = {
    val alreadySorted = SortOrder.orderingSatisfies(child.outputOrdering, windowOrder)
    if (optimizePartial && !alreadySorted) {
      val order = gpuPartitionSpec.map(SortOrder(_, Ascending)) ++ gpuOrderSpec
      Some(new GpuSorter(order, child.output, allMetrics))
    } else {
      None
    }
  }

  private def getRankFunctionType(expr: Expression): RankFunctionType = expr match {
    case GpuRank(_) => RankFunction
    case GpuDenseRank(_) => DenseRankFunction
    case GpuRowNumber => RowNumberFunction
    case _ =>
      throw new UnsupportedOperationException("Only rank, dense_rank and row_number are " +
                                              "currently supported for group limits")
  }

  override protected def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    val numOutputBatches = gpuLongMetric(GpuMetric.NUM_OUTPUT_BATCHES)
    val numOutputRows = gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
    val sortTime = gpuLongMetric(SORT_TIME)
    val passThroughBatches = gpuLongMetric(PARTIAL_PASS_THROUGH_BATCHES)

    val boundPartitionSpec = GpuBindReferences.bindGpuReferences(gpuPartitionSpec, child.output,
      allMetrics)
    val boundOrderSpec = GpuBindReferences.bindReferences(gpuOrderSpec, child.output, allMetrics)
    val budget = if (optimizePartial) Some(RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)) else None
    val sorter = partialSorter
    require(sorter.isDefined || SortOrder.orderingSatisfies(child.outputOrdering, windowOrder),
      "GpuWindowGroupLimitExec requires sorted child input when partialSorter is absent")

    child.executeColumnar().mapPartitions { input =>
      new GpuWindowGroupLimitingIterator(input,
                                         boundPartitionSpec,
                                         boundOrderSpec,
                                         getRankFunctionType(rankLikeFunction),
                                         limit,
                                         numOutputBatches,
                                         numOutputRows,
                                         budget,
                                         sorter,
                                         sortTime,
                                         passThroughBatches)
    }
  }

  override protected def doExecute(): RDD[InternalRow] =
    throw new UnsupportedOperationException("Row-wise execution unsupported!")
}

/**
 * Utility object for checking if a filter condition on a rank column is at least
 * as restrictive as a WindowGroupLimit. This is extracted to allow unit testing.
 *
 * For the optimization to be safe, the filter must keep the same or fewer rows
 * than the WindowGroupLimit. The WindowGroupLimit keeps rows where rank <= limit.
 *
 * Supports patterns matching Spark's InferWindowGroupLimit.extractLimits:
 * - rank <= n, rank < n, rank = n
 * - n >= rank, n > rank, n = rank
 * - AND conditions (extracts minimum limit)
 */
object WindowGroupLimitFilterMatcher {

  /**
   * Checks if the given filter condition limits the rank column to at most `limit` rows.
   *
   * @param condition The filter condition expression
   * @param rankExprId The expression ID of the rank column
   * @param limit The WindowGroupLimit's limit value
   * @return true if the filter is at least as restrictive as rank <= limit
   */
  def filterIsAtLeastAsRestrictive(
      condition: Expression,
      rankExprId: Long,
      limit: Int): Boolean = {

    // Check if expr IS the rank column directly (not just contains it).
    // Spark's InferWindowGroupLimit uses semanticEquals(attr), which checks identity.
    // Using references.exists would incorrectly match COALESCE(rank, 0) or CAST(rank).
    def isRankColumn(expr: Expression): Boolean = expr match {
      case attr: AttributeReference => attr.exprId.id == rankExprId
      case _ => false
    }

    def extractLiteralInt(expr: Expression): Option[Int] = expr match {
      case Literal(value: Int, _) => Some(value)
      case Literal(value: Long, _) if value.isValidInt => Some(value.toInt)
      case _ => None
    }

    /**
     * Extract the effective limit from a single predicate.
     * Returns Some(effectiveLimit) if this predicate limits the rank, None otherwise.
     *
     * Following Spark's InferWindowGroupLimit.extractLimits logic:
     * - EqualTo: limit = value (keeps only that rank)
     * - LessThan: limit = value - 1 (rank < n means rank <= n-1)
     * - LessThanOrEqual: limit = value
     * - GreaterThan (reversed): limit = value - 1
     * - GreaterThanOrEqual (reversed): limit = value
     */
    def extractLimit(predicate: Expression): Option[Int] = predicate match {
      // rank = n: keeps only rank n. Effective limit is n.
      case EqualTo(left, right) if isRankColumn(left) =>
        extractLiteralInt(right)
      case EqualTo(left, right) if isRankColumn(right) =>
        extractLiteralInt(left)

      // rank <= n: keeps ranks 1..n. Effective limit is n.
      case LessThanOrEqual(left, right) if isRankColumn(left) =>
        extractLiteralInt(right)

      // rank < n: equivalent to rank <= n-1. Effective limit is n-1.
      case LessThan(left, right) if isRankColumn(left) =>
        extractLiteralInt(right).map(_ - 1)

      // n >= rank: same as rank <= n. Effective limit is n.
      case GreaterThanOrEqual(left, right) if isRankColumn(right) =>
        extractLiteralInt(left)

      // n > rank: same as rank < n, equivalent to rank <= n-1. Effective limit is n-1.
      case GreaterThan(left, right) if isRankColumn(right) =>
        extractLiteralInt(left).map(_ - 1)

      case _ => None
    }

    /**
     * Split a condition into conjunctive predicates (AND conditions).
     * For example: "a AND b AND c" becomes Seq(a, b, c)
     * A simple condition "a" becomes Seq(a)
     */
    def splitConjunctivePredicates(cond: Expression): Seq[Expression] = {
      cond match {
        case And(left, right) =>
          splitConjunctivePredicates(left) ++ splitConjunctivePredicates(right)
        case other => Seq(other)
      }
    }

    // Split the filter condition into conjunctive predicates and extract limits
    val predicates = splitConjunctivePredicates(condition)
    val limits = predicates.flatMap(extractLimit)

    // If we found any rank-limiting predicates, use the minimum (most restrictive)
    // The filter is safe if this minimum limit is <= the WindowGroupLimit's limit
    if (limits.nonEmpty) {
      limits.min <= limit
    } else {
      false
    }
  }
}
