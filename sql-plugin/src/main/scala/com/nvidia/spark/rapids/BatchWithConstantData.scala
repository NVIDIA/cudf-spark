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

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetry
import com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.types.{DataType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.unsafe.types.UTF8String

/**
 * A row of constant values and the number of batch rows that receive those values.
 */
case class ConstantRowData(rowValue: InternalRow, rowNum: Int)

object ConstantRowData {
  def from(rowValues: Array[InternalRow], rowNums: Array[Int]): Array[ConstantRowData] = {
    rowValues.zip(rowNums).map {
      case (rowValue, rowNum) => ConstantRowData(rowValue, rowNum)
    }
  }

  def from(rowValues: Array[InternalRow], rowNums: Array[Long]): Array[ConstantRowData] = {
    rowValues.zip(rowNums).map {
      case (rowValue, rowNum) =>
        require(rowNum <= Integer.MAX_VALUE, s"Row number $rowNum exceeds max value of an integer.")
        ConstantRowData(rowValue, rowNum.toInt)
    }
  }
}

/**
 * Wraps a columnar batch and the constant values to append to its rows.
 *
 * @param inputBatch           Input ColumnarBatch.
 * @param constantRows         Array of [[ConstantRowData]], where each entry contains an
 *                             InternalRow and a row number pair. These pairs specify how many
 *                             rows receive the constant values.
 * @param constantSchema       Schema of the constant columns.
 */
case class BatchWithConstantData(
    inputBatch: SpillableColumnarBatch,
    constantRows: Array[ConstantRowData],
    constantSchema: StructType) extends AutoCloseable {

  /**
   * Merges constant columns with the input ColumnarBatch.
   *
   * @return Merged ColumnarBatch.
   */
  def mergeWithConstantData(): ColumnarBatch = {
    withResource(inputBatch.getColumnarBatch()) { columnarBatch =>
      if (constantSchema.isEmpty) {
        columnarBatch // No constant columns, return the original batch.
      } else {
        val constantBatch = closeOnExcept(buildConstantColumns()) { constantColumns =>
          val numRows = constantColumns.head.getRowCount.toInt
          new ColumnarBatch(constantColumns.toArray, numRows)
        }
        withResource(constantBatch) { _ =>
          assert(columnarBatch.numRows == constantBatch.numRows)
          GpuColumnVector.combineColumns(columnarBatch, constantBatch)
        }
      }
    }
  }

  /**
   * Builds GPU constant columns by mapping constant values to a sequence of
   * GpuColumnVectors.
   *
   * @return A sequence of GpuColumnVectors, one for each constant column in the schema.
   */
  private def buildConstantColumns(): Seq[GpuColumnVector] = {
    closeOnExcept(new Array[GpuColumnVector](constantSchema.length)) { constantColumns =>
      for ((field, colIndex) <- constantSchema.zipWithIndex) {
        val dataType = field.dataType
        // Create an array to hold the individual columns for each group of rows.
        val groupColumns = constantRows.safeMap {
          case ConstantRowData(valueRow, rowNum) =>
            val singleValue = valueRow.get(colIndex, dataType)
            withResource(GpuScalar.from(singleValue, dataType)) { singleScalar =>
              // Create a column vector from the GPU scalar, associated with the row number.
              ColumnVector.fromScalar(singleScalar, rowNum)
            }
        }

        // Concatenate the individual columns into a single column vector.
        val concatenatedColumn = withResource(groupColumns) { _ =>
          if (groupColumns.length > 1) {
            ColumnVector.concatenate(groupColumns: _*)
          } else {
            groupColumns.head.incRefCount()
          }
        }
        constantColumns(colIndex) = GpuColumnVector.from(concatenatedColumn, field.dataType)
      }
      constantColumns
    }
  }

  override def close(): Unit = {
    inputBatch.close()
  }
}

/**
 * An iterator that provides ColumnarBatch instances by merging existing batches with constant
 * columns. Each constant column added is within the CUDF column size limit.
 * It uses `withRetry` to support retry framework and may spill data if needed.
 *
 * @param batchesWithConstantData List of [[BatchWithConstantData]] instances to be
 *                                 iterated.
 */
class BatchWithConstantDataIterator(batchesWithConstantData: Seq[BatchWithConstantData])
  extends GpuColumnarBatchIterator(true) {
  private val batchIter = batchesWithConstantData.toIterator
  private val retryIter = withRetry(batchIter,
    BatchWithConstantDataUtils.splitBatchInHalf) { attempt =>
    attempt.mergeWithConstantData()
  }

  override def hasNext: Boolean = retryIter.hasNext

  override def next(): ColumnarBatch = {
    retryIter.next()
  }

  override def doClose(): Unit = {
    // Close the batches that have not been iterated.
    batchIter.foreach(_.close())
  }
}

object BatchWithConstantDataUtils {
  /**
   * Splits the batch as needed to fit the appended constant columns within the column size limit.
   *
   * Using an Iterator ensures that the actual merging does not happen until
   * the batch is required, thus avoiding GPU memory wastage.
   *
   * @param batch                 Input batch, will be closed after the call returns
   * @param constantValues        Constant values for each group of rows in the batch
   * @param rowCounts             Number of consecutive rows receiving each entry in constantValues
   * @param constantSchema        Schema of the columns to append
   * @param maxGpuColumnSizeBytes Maximum number of bytes for a GPU column
   * @return a new columnar batch iterator with constant values
   */
  def addConstantValuesToBatch(
      batch: ColumnarBatch,
      rowCounts: Array[Long],
      constantValues: Array[InternalRow],
      constantSchema: StructType,
      maxGpuColumnSizeBytes: Long): GpuColumnarBatchIterator = {
    if (constantSchema.nonEmpty) {
      withResource(batch) { _ =>
        require(rowCounts.length == constantValues.length, "Row counts and constant values must" +
          " be of same length")
        val constantRows = ConstantRowData.from(constantValues, rowCounts)
        val constantGroups = splitConstantDataIntoGroups(constantRows, constantSchema,
          maxGpuColumnSizeBytes)
        val splitBatches = splitAndCombineBatchWithConstantData(batch, constantGroups,
          constantSchema)
        new BatchWithConstantDataIterator(splitBatches)
      }
    } else {
      new SingleGpuColumnarBatchIterator(batch)
    }
  }

  /**
   * Adds a single set of constant values to all rows in a ColumnarBatch ensuring that
   * size of column is less than the maximum column size.
   *
   * @return a new columnar batch iterator with constant values
   * @see [[com.nvidia.spark.rapids.BatchWithConstantDataUtils.addConstantValuesToBatch]]
   */
  def addConstantRowToBatch(
      batch: ColumnarBatch,
      constantValues: InternalRow,
      constantSchema: StructType,
      maxGpuColumnSizeBytes: Long): GpuColumnarBatchIterator = {
    addConstantValuesToBatch(batch, Array(batch.numRows), Array(constantValues), constantSchema,
      maxGpuColumnSizeBytes)
  }

  /**
   * Splits groups of rows with constant values into smaller batches, ensuring that the batch size
   * for each column does not exceed the maximum column size limit.
   *
   * Data structures:
   *  - sizeOfBatch:   Array that stores the size of batches for each column.
   *  - currentBatch:  Array used to hold the rows and constant values of the current batch.
   *  - resultBatches: Array that stores the resulting batches after splitting.
   *
   * Algorithm:
   *  - Initialize `sizeOfBatch` and `resultBatches`.
   *  - Iterate through `constantRows`:
   *    - Get rowsInGroup - This can either be rows from a new group or
   *      rows remaining to be processed if there was a split.
   *    - Calculate the maximum number of rows we can fit in current batch without exceeding limit.
   *    - if max rows that fit < rows in the group, we need to split:
   *      - Append entry (InternalRow, max rows that fit) to the current batch.
   *      - Append current batch to the result batches.
   *      - Reset variables.
   *    - If there was no split,
   *      - Append entry (InternalRow, rowsInGroup) to the current batch.
   *      - Update sizeOfBatch with the group size for each column.
   *      - This implies all remaining rows can be added in current batch without exceeding limit.
   *
   * Example:
   * {{{
   * Input:
   *    row counts:      [10, 40, 70, 10, 11]
   *    constant values: [ [abc, ab], [bc, ab], [abc, bc], [aa, cc], [ade, fd] ]
   *    limit:  300 bytes
   *
   * Result:
   * [
   *  [ (10, [abc, ab]), (40, [bc, ab]), (63, [abc, bc]) ],
   *  [ (7, [abc, bc]), (10, [aa, cc]), (11, [ade, fd]) ]
   * ]
   * }}}
   *
   * @param constantRows          Ordered per-group row counts and constant values.
   * @param constantSchema        Spark schema of the constant columns.
   * @param maxGpuColumnSizeBytes Maximum allowed byte size per variable-width GPU column in a
   *                              single output batch.
   * @return An array of batches, containing (row counts, constant values) pairs,
   *         such that each batch's size is less than column size limit.
   * @throws java.lang.IllegalArgumentException if any single non-null variable-width constant
   *                                            value (or nested struct child) exceeds
   *                                            `maxGpuColumnSizeBytes`.
   */
  def splitConstantDataIntoGroups(
      constantRows: Array[ConstantRowData],
      constantSchema: StructType,
      maxGpuColumnSizeBytes: Long): Array[Array[ConstantRowData]] = {
    val resultBatches = ArrayBuffer[Array[ConstantRowData]]()
    val currentBatch = ArrayBuffer[ConstantRowData]()
    val sizeOfBatch = Array.fill(constantSchema.length)(0L)
    var groupIndex = 0
    var splitOccurred = false
    var rowsInGroup = 0
    var processNextGroup = true
    while (groupIndex < constantRows.length) {
      if (processNextGroup) {
        rowsInGroup = constantRows(groupIndex).rowNum
      }
      val constantValues = constantRows(groupIndex).rowValue
      // Calculate the maximum number of rows that can fit in current batch.
      val maxRows = calculateMaxRows(rowsInGroup, constantValues, constantSchema,
        sizeOfBatch, maxGpuColumnSizeBytes)
      // Splitting occurs if for any column, maximum rows we can fit is less than rows in the group.
      splitOccurred = maxRows < rowsInGroup
      if (splitOccurred) {
        if (maxRows > 0) {
          currentBatch.append(ConstantRowData(constantValues, maxRows))
        }
        resultBatches.append(currentBatch.toArray)
        currentBatch.clear()
        java.util.Arrays.fill(sizeOfBatch, 0)
        rowsInGroup -= maxRows
      } else {
        // If there was no split, all rows can fit in current batch.
        currentBatch.append(ConstantRowData(constantValues, rowsInGroup))
        val columnSizes = calculateConstantColumnSizes(rowsInGroup, constantValues, constantSchema)
        sizeOfBatch.indices.foreach(i => sizeOfBatch(i) += columnSizes(i))
      }
      // If there was no split or there are no rows to process, get the next group
      // else process remaining rows in current group.
      processNextGroup = !splitOccurred || rowsInGroup == 0
      if(processNextGroup) {
        // Process the next group
        groupIndex += 1
      }
    }
    // Add the last remaining batch to resultBatches
    if (currentBatch.nonEmpty) {
      resultBatches.append(currentBatch.toArray)
    }
    resultBatches.toArray
  }

  /**
   * Bytes a single constant value adds to its largest variable-width cuDF column. Struct
   * children are separate cuDF columns, so a struct value is sized by its largest child.
   */
  private def variableWidthSize(value: Any, dataType: DataType): Long = (value, dataType) match {
    case (s: UTF8String, _) => s.numBytes
    case (b: Array[Byte], _) => b.length
    case (row: InternalRow, st: StructType) =>
      st.fields.indices.foldLeft(0L) { (maxSize, i) =>
        if (row.isNullAt(i)) {
          maxSize
        } else {
          math.max(maxSize, variableWidthSize(row.get(i, st(i).dataType), st(i).dataType))
        }
      }
    case _ => 0L
  }

  private def valueSizes(values: InternalRow, constantSchema: StructType): Seq[Long] =
    constantSchema.zipWithIndex.map { case (field, colIndex) =>
      if (values.isNullAt(colIndex)) {
        0L
      } else {
        variableWidthSize(values.get(colIndex, field.dataType), field.dataType)
      }
    }

  /**
   * Calculates the size of a group for each column as 'size of single value * number of rows'
   */
  private def calculateConstantColumnSizes(rowNum: Int, values: InternalRow,
      constantSchema: StructType): Seq[Long] = {
    // Assumption: Columns of fixed-width data types would have fit already.
    valueSizes(values, constantSchema).map(rowNum.toLong * _)
  }

  /**
   * Calculate the maximum number of rows that can fit into a batch without exceeding limit.
   * This value is capped at the number of rows in the group.
   */
  private def calculateMaxRows(rowNum: Int, values: InternalRow, constantSchema: StructType,
      sizeOfBatch: Array[Long], maxGpuColumnSizeBytes: Long): Int = {
    valueSizes(values, constantSchema).zipWithIndex.map { case (sizeOfSingleValue, colIndex) =>
      if (sizeOfSingleValue == 0 || rowNum == 0) {
        rowNum
      } else {
        require(sizeOfSingleValue <= maxGpuColumnSizeBytes,
          s"Constant value of $sizeOfSingleValue bytes exceeds max GPU column size " +
            s"$maxGpuColumnSizeBytes bytes")
        val availableSpace = maxGpuColumnSizeBytes - sizeOfBatch(colIndex)
        val maxRows = math.min(Int.MaxValue.toLong, availableSpace / sizeOfSingleValue).toInt
        // Cap it at rowNum to ensure it doesn't exceed the available rows in the group
        Math.min(maxRows, rowNum)
      }
    }.min
  }

  /**
   * Splits the input ColumnarBatch into smaller batches, wraps these batches with constant
   * data, and returns them as a sequence of [[BatchWithConstantData]].
   *
   * This function does not take ownership of `batch`, and callers should make sure to close.
   *
   * @note Constant values are merged with the columnar batches lazily by the resulting Iterator
   *       to save GPU memory.
   * @param batch Input ColumnarBatch.
   * @param constantRowGroups Groups of constant values and their row counts, one group per
   *                          output batch. See the example in `splitConstantDataIntoGroups()`.
   * @param constantSchema Schema of the constant columns.
   * @return Sequence of [[BatchWithConstantData]]
   */
  private def splitAndCombineBatchWithConstantData(
      batch: ColumnarBatch,
      constantRowGroups: Array[Array[ConstantRowData]],
      constantSchema: StructType): Seq[BatchWithConstantData] = {
    val splitIndices = calculateSplitIndices(constantRowGroups)
    closeOnExcept(splitColumnarBatch(batch, splitIndices)) { splitColumnarBatches =>
      val totalRowsInSplitBatches = splitColumnarBatches.map(_.numRows()).sum
      assert(totalRowsInSplitBatches == batch.numRows())
      assert(splitColumnarBatches.length == constantRowGroups.length)
      // Combine the split GPU ColumnVectors with the constant columns.
      splitColumnarBatches.zip(constantRowGroups).map {
        case (spillableBatch, constantRows) =>
          BatchWithConstantData(spillableBatch, constantRows, constantSchema)
      }
    }
  }

  /**
   * Helper method to calculate split indices for dividing ColumnarBatch based on the row counts.
   *
   * Example,
   * {{{
   * Input - Array of arrays having (row counts, InternalRow) pairs:
   * [
   *  [ (10, [abc, ab]), (40, [bc, ab]), (63, [abc, bc]) ],
   *  [ (7, [abc, bc]), (10, [aa, cc]), (11, [ade, fd]) ],
   *  [ (4, [ac, gbc]), (7, [aa, tt]), (15, [ate, afd]) ]
   * ]
   *
   * Result -
   *  - Row counts for each batch: [ 10+40+30, 7+10+11, 4+7+15 ] = [ 80, 28, 26 ]
   *  - Split Indices: [ 80, 108 ]
   *  - ColumnarBatch with 134 rows will be split in three batches having
   *    `[ 80, 28, 26 ]` rows in each.
   *}}}
   *
   * @param constantRowGroups Groups of constant values and their row counts, one group per
   *                          output batch. See the example in `splitConstantDataIntoGroups()`.
   * @return A sequence of split indices.
   */
  private def calculateSplitIndices(
      constantRowGroups: Array[Array[ConstantRowData]]): Seq[Int] = {
    // Calculate the row counts for each batch
    val rowCountsForEachBatch = constantRowGroups.map(group =>
      group.map {
        case ConstantRowData(_, rowNum) => rowNum
      }.sum
    )
    // Calculate split indices using cumulative sum
    rowCountsForEachBatch.scanLeft(0)(_ + _).drop(1).dropRight(1)
  }

  /**
   * Split a ColumnarBatch into multiple ColumnarBatches based on indices.
   */
  private def splitColumnarBatch(input: ColumnarBatch,
      splitIndices: Seq[Int]): Seq[SpillableColumnarBatch] = {
    if (splitIndices.isEmpty) {
      Seq(SpillableColumnarBatch(GpuColumnVector.incRefCounts(input),
        SpillPriorities.ACTIVE_ON_DECK_PRIORITY))
    } else if (input.numCols() == 0) {
      // calculate the number of rows for each batch based on the split indices
      val batchRows =
        splitIndices.head +: splitIndices.zip(splitIndices.tail :+ input.numRows()).map {
          case (startRow, endRow) => endRow - startRow
        }
      batchRows.map(numRows => new JustRowsColumnarBatch(numRows))
    } else {
      val schema = GpuColumnVector.extractTypes(input)
      val splitInput = withResource(GpuColumnVector.from(input)) { table =>
        table.contiguousSplit(splitIndices: _*)
      }
      splitInput.safeMap { ct =>
        SpillableColumnarBatch(ct, schema, SpillPriorities.ACTIVE_BATCHING_PRIORITY)
      }
    }
  }

  /**
   * Splits an array of `ConstantRowData` into two halves of equal size.
   *
   * Example 1,
   * {{{
   * Input:
   *   constantRows: [ (1000, [ab, cd]), (2000, [def, add]) ]
   *   target rows: 1500
   *
   * Result:
   *   [
   *      [ (1000, [ab, cd]), (500 [def, add]) ],
   *      [ (1500, [def, add]) ]
   *   ]
   * }}}
   *
   * Example 2,
   * {{{
   * Input:
   *   constantRows: [ (1000, [ab, cd]) ]
   *   target rows: 500
   *
   * Result:
   *   [
   *      [ (500, [ab, cd]) ],
   *      [ (500, [ab, cd]) ]
   *   ]
   * }}}
   *
   * @note This function ensures that splitting is possible even in cases where there is a single
   * large group of rows, down to a single row.
   */
  def splitConstantDataInHalf(
      constantRows: Array[ConstantRowData]): Array[Array[ConstantRowData]] = {
    val totalRows = constantRows.map(_.rowNum).sum
    if (totalRows <= 1) {
      // cannot split input with one row
      Array(constantRows)
    } else {
      var remainingRows = totalRows / 2
      var rowsAddedToLeft = 0
      var rowsAddedToRight = 0
      val leftHalf = ArrayBuffer[ConstantRowData]()
      val rightHalf = ArrayBuffer[ConstantRowData]()
      constantRows.foreach { constantRow: ConstantRowData =>
        if (remainingRows > 0) {
          // Add rows to the left half, up to the remaining rows available
          val rowsToAddToLeft = Math.min(constantRow.rowNum, remainingRows)
          leftHalf += constantRow.copy(rowNum = rowsToAddToLeft)
          rowsAddedToLeft += rowsToAddToLeft
          remainingRows -= rowsToAddToLeft
          if (remainingRows <= 0) {
            // Add remaining rows to the right half
            val rowsToAddToRight = constantRow.rowNum - rowsToAddToLeft
            rightHalf += constantRow.copy(rowNum = rowsToAddToRight)
            rowsAddedToRight += rowsToAddToRight
          }
        } else {
          rightHalf += constantRow
          rowsAddedToRight += constantRow.rowNum
        }
      }
      assert((rowsAddedToLeft + rowsAddedToRight) == totalRows)
      Array(leftHalf.toArray, rightHalf.toArray)
    }
  }

  /**
   * Splits a `BatchWithConstantData` into two halves, each containing roughly half the data.
   * This function is used by the retry framework.
   */
  def splitBatchInHalf: BatchWithConstantData => Seq[BatchWithConstantData] = {
    (batchWithConstants: BatchWithConstantData) => {
      withResource(batchWithConstants) { _ =>
        // Split the constant values and their row counts into two halves
        val splitConstantData = splitConstantDataInHalf(batchWithConstants.constantRows)
        if (splitConstantData.length < 2) {
          throw new GpuSplitAndRetryOOM("GPU OutOfMemory: cannot split input with one row")
        }
        // Split the batch into two halves
        withResource(batchWithConstants.inputBatch.getColumnarBatch()) { cb =>
          splitAndCombineBatchWithConstantData(cb, splitConstantData,
            batchWithConstants.constantSchema)
        }
      }
    }
  }
}
