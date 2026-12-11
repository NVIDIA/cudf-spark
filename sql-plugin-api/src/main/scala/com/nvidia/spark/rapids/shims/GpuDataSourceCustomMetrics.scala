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

package com.nvidia.spark.rapids.shims

import org.apache.spark.sql.connector.read.PartitionReader
import org.apache.spark.sql.vectorized.ColumnarBatch

private[rapids] trait GpuDataSourceCustomMetrics extends Serializable {
  def readerOpened(reader: PartitionReader[ColumnarBatch]): Unit

  def readerProgress(reader: PartitionReader[ColumnarBatch]): Unit

  def readerFinished(reader: PartitionReader[ColumnarBatch]): Unit
}

private[rapids] abstract class GpuDataSourceCustomMetricsFactory extends Serializable {
  def create(): GpuDataSourceCustomMetrics
}

private object NoopGpuDataSourceCustomMetrics extends GpuDataSourceCustomMetrics {
  override def readerOpened(reader: PartitionReader[ColumnarBatch]): Unit = { /* No-op */ }

  override def readerProgress(reader: PartitionReader[ColumnarBatch]): Unit = { /* No-op */ }

  override def readerFinished(reader: PartitionReader[ColumnarBatch]): Unit = { /* No-op */ }
}

private object NoopGpuDataSourceCustomMetricsFactory
    extends GpuDataSourceCustomMetricsFactory {
  override def create(): GpuDataSourceCustomMetrics = NoopGpuDataSourceCustomMetrics
}
