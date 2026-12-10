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

package com.nvidia.spark.rapids.perf

import org.apache.hadoop.fs.Path

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.connector.read.PartitionReaderFactory
import org.apache.spark.sql.execution.datasources.InMemoryFileIndex
import org.apache.spark.sql.execution.datasources.v2.FileScan
import org.apache.spark.sql.sources.Filter
import org.apache.spark.sql.types.StructType

/**
 * A planning-only file scan with history support.
 *
 * This extends `FileScan` as GPU scans do. Spark 5's `ParquetScan` inherits a final `partitions`
 * from `RuntimePartitionPruningFileScan`, so it cannot be mixed with `HistorySizedFileScan`.
 */
class TestHistoryFileScan(
    override val sparkSession: SparkSession,
    override val fileIndex: InMemoryFileIndex,
    override val dataSchema: StructType,
    override val readPartitionSchema: StructType = StructType(Nil))
  extends FileScan with HistorySizedFileScan {
  override val readDataSchema: StructType = dataSchema
  override val partitionFilters: Seq[Expression] = Seq.empty
  override val dataFilters: Seq[Expression] = Seq.empty
  override def pushedFilters: Array[Filter] = Array.empty

  override def isSplitable(path: Path): Boolean = true

  override def createReaderFactory(): PartitionReaderFactory =
    throw new UnsupportedOperationException("not used by planning tests")
}
