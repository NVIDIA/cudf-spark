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

package com.nvidia.spark.rapids.iceberg.parquet

import java.util.{Map => JMap}

import scala.annotation.tailrec

import ai.rapids.cudf.ParquetOptions
import com.nvidia.spark.rapids.{CachedGpuBatchIterator, DateTimeRebaseCorrected, GpuSemaphore,
  RmmRapidsRetryIterator, SpillableHostBuffer}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.fileio.iceberg.IcebergFileIO
import com.nvidia.spark.rapids.iceberg.IcebergDeletionVector
import com.nvidia.spark.rapids.iceberg.data.GpuDeleteFilter
import com.nvidia.spark.rapids.parquet.{CpuCompressionConfig, ParquetPartitionReader}
import org.apache.hadoop.fs.Path
import org.apache.parquet.hadoop.metadata.BlockMetaData

import org.apache.spark.TaskContext
import org.apache.spark.sql.rapids.InputFileUtils
import org.apache.spark.sql.types.{DataType, LongType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class GpuSingleThreadIcebergParquetReader(
    val rapidsFileIO: IcebergFileIO,
    val files: Seq[IcebergPartitionedFile],
    val constantsProvider: IcebergPartitionedFile => JMap[Integer, _],
    val gpuDeleteProvider: IcebergPartitionedFile => Option[GpuDeleteFilter],
    val deletionVectorProvider: IcebergPartitionedFile => Option[IcebergDeletionVector],
    override val conf: GpuIcebergParquetReaderConf) extends GpuIcebergParquetReader  {

  private val taskIterator = files.iterator
  private var gpuDeleteFilter: Option[GpuDeleteFilter] = None
  private var parquetIterator: SingleFileReader = _
  private var dataIterator: Iterator[ColumnarBatch] = _

  override def hasNext: Boolean = {
    ensureParquetReader()
    if (parquetIterator == null) {
      return false
    }
    dataIterator.hasNext
  }

  override def next(): ColumnarBatch = {
    if (!hasNext) {
      throw new NoSuchElementException("No more elements")
    }
    dataIterator.next()
  }

  @tailrec
  private def ensureParquetReader(): Unit = {
    if (parquetIterator == null) {
      if (taskIterator.hasNext) {
        val file = taskIterator.next()

        val deleteFilter = gpuDeleteProvider(file)
        val deletionVector = closeOnExcept(deleteFilter) { _ =>
          deletionVectorProvider(file)
        }
        parquetIterator = closeOnExcept(deletionVector) { _ =>
          closeOnExcept(deleteFilter) { _ =>
            new SingleFileReader(rapidsFileIO, file, constantsProvider(file),
              deleteFilter, deletionVector, conf)
          }
        }
        gpuDeleteFilter = deleteFilter
        dataIterator = gpuDeleteFilter
          .map(_.filterAndDelete(parquetIterator))
          .getOrElse(parquetIterator)
        // update the current file for Spark's filename() function
        InputFileUtils.setInputFileBlock(file.path.toString, file.start, file.length)
      }
    } else {
      if (!dataIterator.hasNext) {
        withResource(parquetIterator) { _ =>
          parquetIterator = null
          dataIterator = null
          withResource(gpuDeleteFilter) { _ =>
            gpuDeleteFilter = None
          }
        }
        ensureParquetReader()
      }
    }
  }

  override def close(): Unit = {
    withResource(parquetIterator) { _ =>
      parquetIterator = null
      dataIterator = null
      withResource(gpuDeleteFilter) { _ =>
        gpuDeleteFilter = None
      }
    }
  }
}

private class SingleFileReader(
    val rapidsFileIO: IcebergFileIO,
    val file: IcebergPartitionedFile,
    val idToConstant: JMap[Integer, _],
    val deleteFilter: Option[GpuDeleteFilter],
    val deletionVector: Option[IcebergDeletionVector],
    override val conf: GpuIcebergParquetReaderConf)
  extends GpuIcebergParquetReader {

  private var inited = false
  private lazy val (reader, postProcessor) = open()

  override def close(): Unit = {
    try {
      if (inited) {
        withResource(reader) { _ => }
      }
    } finally {
      withResource(deletionVector) { _ => }
    }
  }

  override def hasNext: Boolean = reader.next()

  override def next(): ColumnarBatch = {
    postProcessor.process(reader.get())
  }

  private def open() = {
    val requiredSchema = deleteFilter.map(_.requiredSchema).getOrElse(conf.expectedSchema)
    val readerConf = conf

    val (filteredParquet, shadedFileReadSchema) =
      super.filterParquetBlocks(file, requiredSchema, deletionVector.isDefined)

    val parquetPartReader = new ParquetPartitionReader(
      rapidsFileIO,
      conf.conf,
      file.sparkPartitionedFile,
      new Path(file.file.getDelegate.location()),
      filteredParquet.blocks,
      filteredParquet.schema,
      true, // Iceberg has already resolved the physical schema by field ID.
      filteredParquet.readSchema,
      StructType(Nil), // partition values are not added by this reader
      conf.parquetDebugDumpPrefix,
      conf.parquetDebugDumpAlways,
      conf.maxBatchSizeRows,
      conf.maxBatchSizeBytes,
      conf.targetBatchSizeBytes,
      conf.useChunkedReader,
      conf.maxChunkedReaderMemoryUsageSizeBytes,
      conf.skipReadEstimate,
      CpuCompressionConfig.disabled(),
      conf.metrics,
      DateTimeRebaseCorrected, // dateRebaseMode
      DateTimeRebaseCorrected, // timestampRebaseMode
      true, // hasInt96Timestamps
      false) { // useFieldId
      override protected def readBuffer(
          parquetOpts: ParquetOptions,
          colTypes: Array[DataType],
          chunkedBlocks: Seq[BlockMetaData],
          dataBuffer: SpillableHostBuffer): Iterator[ColumnarBatch] = {
        deletionVector.map { dv =>
          RmmRapidsRetryIterator.withRetryNoSplit(dataBuffer) { spillableBuffer =>
            val hostBuffer = spillableBuffer.getDataHostBuffer()
            closeOnExcept(hostBuffer) { _ =>
              GpuSemaphore.acquireIfNecessary(TaskContext.get())
            }
            val producer = GpuIcebergDeletionVector.makeProducer(
              readerConf.useChunkedReader, readerConf.maxChunkedReaderMemoryUsageSizeBytes,
              readerConf.conf, readerConf.targetBatchSizeBytes, parquetOpts, Array(hostBuffer),
              readerConf.metrics, DateTimeRebaseCorrected, DateTimeRebaseCorrected,
              true, // The deletion-vector producer also evolves the physical schema.
              useFieldId = false, filteredParquet.readSchema, filteredParquet.schema,
              Array(file.sparkPartitionedFile), readerConf.parquetDebugDumpPrefix,
              readerConf.parquetDebugDumpAlways, dv, chunkedBlocks)
            CachedGpuBatchIterator(producer, LongType +: colTypes)
          }
        }.getOrElse(super.readBuffer(parquetOpts, colTypes, chunkedBlocks, dataBuffer))
      }
    }

    val postProcessor = new GpuParquetReaderPostProcessor(filteredParquet,
      idToConstant,
      requiredSchema,
      shadedFileReadSchema,
      conf.metrics)

    inited = true
    (parquetPartReader, postProcessor)
  }
}
