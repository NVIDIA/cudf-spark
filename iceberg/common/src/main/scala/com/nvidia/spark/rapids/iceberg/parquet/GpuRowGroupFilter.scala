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

package com.nvidia.spark.rapids.iceberg.parquet

import java.util.function.BiConsumer

import com.nvidia.spark.rapids.{GpuMetric, LocalGpuMetric, NoopMetric}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric.{ICEBERG_BLOOM_FILTER_TIME, ICEBERG_BLOOM_LOAD_TIME,
  ICEBERG_DICT_FILTER_TIME, ICEBERG_DICT_LOAD_TIME}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.Expression
import org.apache.iceberg.parquet.{ParquetBloomRowGroupFilter, ParquetDictionaryRowGroupFilter, ParquetMetricsRowGroupFilter}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType

/** Evaluates whether a Parquet row group should be read for an Iceberg scan predicate. */
trait GpuRowGroupFilter extends AutoCloseable {
  def shouldRead(block: BlockMetaData): Boolean

  override def close(): Unit = {}
}

object GpuRowGroupFilter {
  val AcceptAll: GpuRowGroupFilter = new GpuRowGroupFilter {
    override def shouldRead(block: BlockMetaData): Boolean = true
  }
}

final class GpuStatsRowGroupFilter(
    fileSchema: MessageType,
    requiredSchema: Schema,
    filter: Expression,
    caseSensitive: Boolean) extends GpuRowGroupFilter {
  private val stats = new ParquetMetricsRowGroupFilter(requiredSchema, filter, caseSensitive)

  override def shouldRead(block: BlockMetaData): Boolean = {
    stats.shouldRead(fileSchema, block)
  }
}

final class GpuDictionaryRowGroupFilter(
    reader: GpuParquetFileReader,
    fileSchema: MessageType,
    requiredSchema: Schema,
    filter: Expression,
    caseSensitive: Boolean,
    metrics: Map[String, GpuMetric],
    recordTimeMetric: BiConsumer[String, java.lang.Long]) extends GpuRowGroupFilter {
  private val recordFilterTimer =
    metrics.get(ICEBERG_DICT_FILTER_TIME).exists(GpuMetric.isTimeMetric)
  private val recordLoadTimer =
    metrics.get(ICEBERG_DICT_LOAD_TIME).exists(GpuMetric.isTimeMetric)
  // GpuMetric.ns has mutable timer state, so each file needs its own timer.
  private val localFilterTime = if (recordFilterTimer) new LocalGpuMetric else NoopMetric
  private val localLoadTime = if (recordLoadTimer) new LocalGpuMetric else NoopMetric
  private val dictionary =
    new ParquetDictionaryRowGroupFilter(requiredSchema, filter, caseSensitive)
  private val dictionaries = reader.getDictionaryReaders(localLoadTime)

  override def shouldRead(block: BlockMetaData): Boolean = {
    localFilterTime.ns {
      withResource(dictionaries.apply(block)) { store =>
        dictionary.shouldRead(fileSchema, block, store)
      }
    }
  }

  override def close(): Unit = {
    if (recordFilterTimer) {
      recordTimeMetric.accept(ICEBERG_DICT_FILTER_TIME, localFilterTime.value)
    }
    if (recordLoadTimer) {
      recordTimeMetric.accept(ICEBERG_DICT_LOAD_TIME, localLoadTime.value)
    }
  }
}

final class GpuBloomRowGroupFilter(
    reader: GpuParquetFileReader,
    fileSchema: MessageType,
    requiredSchema: Schema,
    filter: Expression,
    caseSensitive: Boolean,
    metrics: Map[String, GpuMetric],
    recordTimeMetric: BiConsumer[String, java.lang.Long]) extends GpuRowGroupFilter {
  private val recordFilterTimer =
    metrics.get(ICEBERG_BLOOM_FILTER_TIME).exists(GpuMetric.isTimeMetric)
  private val recordLoadTimer =
    metrics.get(ICEBERG_BLOOM_LOAD_TIME).exists(GpuMetric.isTimeMetric)
  // GpuMetric.ns has mutable timer state, so each file needs its own timer.
  private val localFilterTime = if (recordFilterTimer) new LocalGpuMetric else NoopMetric
  private val localLoadTime = if (recordLoadTimer) new LocalGpuMetric else NoopMetric
  private val bloom = new ParquetBloomRowGroupFilter(requiredSchema, filter, caseSensitive)
  private val blooms = reader.getBloomFilterReaders(localLoadTime)

  override def shouldRead(block: BlockMetaData): Boolean = {
    localFilterTime.ns {
      bloom.shouldRead(fileSchema, block, blooms.apply(block))
    }
  }

  override def close(): Unit = {
    if (recordFilterTimer) {
      recordTimeMetric.accept(ICEBERG_BLOOM_FILTER_TIME, localFilterTime.value)
    }
    if (recordLoadTimer) {
      recordTimeMetric.accept(ICEBERG_BLOOM_LOAD_TIME, localLoadTime.value)
    }
  }
}

final class GpuCompositeRowGroupFilter(filters: Seq[GpuRowGroupFilter]) extends GpuRowGroupFilter {
  override def shouldRead(block: BlockMetaData): Boolean = {
    filters.forall(_.shouldRead(block))
  }

  override def close(): Unit = {
    filters.safeClose()
  }
}
