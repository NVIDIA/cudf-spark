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

package com.nvidia.spark.rapids.parquet

import java.io.OutputStream

import scala.collection.JavaConverters._

import ai.rapids.cudf.{ColumnVector, Scalar, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.shims.parquet.GpuParquetUtilsShims
import org.apache.parquet.format.converter.ParquetMetadataConverter
import org.apache.parquet.hadoop.metadata.{BlockMetaData, ColumnChunkMetaData, ColumnPath, FileMetaData, ParquetMetadata}
import org.apache.parquet.schema.MessageType

import org.apache.spark.internal.Logging

object GpuParquetUtils extends Logging {
  /**
   * Builds a column from file-relative row ranges in batch order with a fixed number of GPU
   * operations regardless of the number of ranges. The caller owns the result.
   */
  private[rapids] def buildRowIndexColumn(rowGroupRanges: Array[(Long, Int)]): ColumnVector = {
    if (rowGroupRanges.isEmpty) {
      ColumnVector.fromLongs()
    } else if (rowGroupRanges.length == 1) {
      val (offset, numRows) = rowGroupRanges.head
      withResource(Scalar.fromLong(offset))(ColumnVector.sequence(_, numRows))
    } else {
      // index = (range start - rows in earlier ranges) repeated for each row + position in batch
      val shifts = new Array[Long](rowGroupRanges.length)
      val counts = new Array[Int](rowGroupRanges.length)
      var previousRows = 0L
      rowGroupRanges.zipWithIndex.foreach { case ((offset, numRows), i) =>
        shifts(i) = offset - previousRows
        counts(i) = numRows
        previousRows += numRows
      }
      val repeated = withResource(ColumnVector.fromLongs(shifts: _*)) { shiftColumn =>
        withResource(ColumnVector.fromInts(counts: _*)) { countColumn =>
          withResource(new Table(shiftColumn))(_.repeat(countColumn))
        }
      }
      withResource(repeated) { repeatedShifts =>
        withResource(Scalar.fromLong(0L)) { zero =>
          withResource(ColumnVector.sequence(zero, Math.toIntExact(previousRows))) { positions =>
            repeatedShifts.getColumn(0).add(positions)
          }
        }
      }
    }
  }

  def writeFooter(
      out: OutputStream,
      fileMetadata: FileMetaData,
      blocks: Seq[BlockMetaData]): Unit = {
    val footer = new ParquetMetadata(fileMetadata, blocks.asJava)
    val metadata = new ParquetMetadataConverter()
      .toParquetMetadata(ParquetPartitionReader.PARQUET_VERSION, footer)
    org.apache.parquet.format.Util.writeFileMetaData(metadata, out)
  }

  /**
   * Relocate encoded column chunks packed consecutively from outputStart. Only page bytes are
   * copied, so column/offset indexes and bloom filters from the original file are not retained.
   */
  @scala.annotation.nowarn("msg=method getPath in class ColumnChunkMetaData is deprecated")
  def relocateBlock(block: BlockMetaData, outputStart: Long): BlockMetaData = {
    var position = outputStart
    val columns = block.getColumns.asScala.map { column =>
      val adjustment = Math.subtractExact(position, column.getStartingPos)
      val dictionaryOffset = if (column.getDictionaryPageOffset > 0) {
        Math.addExact(column.getDictionaryPageOffset, adjustment)
      } else {
        0L
      }
      val rewritten = ColumnChunkMetaData.get(
        column.getPath,
        column.getPrimitiveType,
        column.getCodec,
        column.getEncodingStats,
        column.getEncodings,
        column.getStatistics,
        // Keep the dictionary page inside the read range even when parquet-mr drops its
        // offset because the source file has no encoding statistics.
        Math.addExact(column.getStartingPos, adjustment),
        dictionaryOffset,
        column.getValueCount,
        column.getTotalSize,
        column.getTotalUncompressedSize)
      position = Math.addExact(position, column.getTotalSize)
      rewritten
    }
    newBlockMeta(block, columns.toSeq)
  }

  /**
   * Trim block metadata to contain only the column chunks that occur in the specified schema.
   * The column chunks that are returned are preserved verbatim
   * (i.e.: file offsets remain unchanged).
   *
   * @param readSchema the clipped schema with physical column names
   * @param blocks the block metadata from the original Parquet file
   * @return the updated block metadata with undesired column chunks removed
   */
  @scala.annotation.nowarn(
    "msg=method getPath in class ColumnChunkMetaData is deprecated"
  )
  def clipBlocksToSchema(
      readSchema: MessageType,
      blocks: java.util.List[BlockMetaData]): Seq[BlockMetaData] = {
    // Schema clipping has already resolved names and IDs, preserving physical names.
    // Match exact components: case-folding can retain excluded fields, and joining with
    // dots would conflate a flat "a.b" with the struct field a.b.
    val pathSet = readSchema.getPaths.asScala.map(path => ColumnPath.get(path: _*)).toSet
    blocks.asScala.toSeq.map { oldBlock =>
      //noinspection ScalaDeprecation
      val newColumns = oldBlock.getColumns.asScala.filter(c => pathSet.contains(c.getPath))
      newBlockMeta(oldBlock, newColumns.toSeq)
    }
  }

  /**
   * Build a new BlockMetaData from an existing one, but with a new set of column chunks metadata.
   *
   * @param existingMetadata the existing BlockMetaData to copy row count and row index offset from
   * @param columns the new column chunks to reference in the new BlockMetaData
   * @return the new BlockMetaData
   */
  def newBlockMeta(
      existingMetadata: BlockMetaData,
      columns: Seq[ColumnChunkMetaData]): BlockMetaData = {
    GpuParquetUtilsShims.newBlockMeta(existingMetadata, columns)
  }
}
