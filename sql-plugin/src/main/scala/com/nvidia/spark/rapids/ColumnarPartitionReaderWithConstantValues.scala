/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.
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

import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.connector.read.PartitionReader
import org.apache.spark.sql.execution.datasources.PartitionedFile
import org.apache.spark.sql.types.StructType
import org.apache.spark.sql.vectorized.ColumnarBatch


/**
 * Appends constant columns to each batch from `fileReader`. Each scalar value is repeated
 * for every row in the batch.
 */
class ColumnarPartitionReaderWithConstantValues(
    fileReader: PartitionReader[ColumnarBatch],
    constantValues: InternalRow,
    constantSchema: StructType,
    maxGpuColumnSizeBytes: Long) extends PartitionReader[ColumnarBatch] {
  override def next(): Boolean = {
    outputIter.hasNext || fileReader.next()
  }
  private var outputIter: Iterator[ColumnarBatch] = Iterator.empty

  override def get(): ColumnarBatch = {
    if (constantSchema.isEmpty) {
      fileReader.get()
    } else if (outputIter.hasNext) {
      outputIter.next()
    } else {
      val fileBatch: ColumnarBatch = fileReader.get()
      outputIter = BatchWithConstantDataUtils.addConstantValuesToBatch(fileBatch,
        Array(fileBatch.numRows), Array(constantValues), constantSchema, maxGpuColumnSizeBytes)
      outputIter.next()
    }
  }

  override def close(): Unit = {
    fileReader.close()
  }
}

object ColumnarPartitionReaderWithConstantValues {
  def newReader(partFile: PartitionedFile,
      baseReader: PartitionReader[ColumnarBatch],
      constantSchema: StructType,
      maxGpuColumnSizeBytes: Long): PartitionReader[ColumnarBatch] = {
    new ColumnarPartitionReaderWithConstantValues(baseReader, partFile.partitionValues,
      constantSchema, maxGpuColumnSizeBytes)
  }
}
