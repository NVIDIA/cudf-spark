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

package com.nvidia.spark.rapids.parquet

import ai.rapids.cudf._
import ai.rapids.cudf.{ParquetChunkedReader => JniParquetChunkedReader}

/**
 * An interator that reads Parquet files in chunks and produce a `Table` for each chunk.
 */
trait ChunkedReader extends AutoCloseable {
  def hasNext: Boolean
  def next: Table
}

/**
 * A simple wrapper to adapt the JniParquetChunkedReader to the ChunkedReader interface.
 */
case class ParquetChunkedReader(delegate: JniParquetChunkedReader) extends ChunkedReader {
  override def hasNext: Boolean = delegate.hasNext
  override def next: Table = delegate.readChunk()
  override def close(): Unit = delegate.close()
}
