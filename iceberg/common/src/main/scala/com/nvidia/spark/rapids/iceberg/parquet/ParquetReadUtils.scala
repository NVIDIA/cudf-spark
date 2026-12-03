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

import java.util.{Collections, List => JList}
import java.util.function.{BiPredicate, Function => JFunction, IntPredicate}

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.{GpuMetric, NoopMetric}
import com.nvidia.spark.rapids.GpuMetric.{ICEBERG_BLOOM_FILTER_TIME, ICEBERG_BLOOM_LOAD_COUNT,
  ICEBERG_BLOOM_LOAD_TIME, ICEBERG_DICT_FILTER_TIME, ICEBERG_ROW_GROUPS_PRUNED_BY_BLOOM}
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.{Binder, Expression}
import org.apache.iceberg.parquet.{ParquetBloomRowGroupFilter, ParquetDictionaryRowGroupFilter, ParquetMetricsRowGroupFilter, ParquetSchemaUtil}
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.column.page.DictionaryPageReadStore
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.{BloomFilterReader, ParquetFileReader}
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType

/** Compatibility implementations used by Iceberg shims before 1.12. */
object ParquetReadUtils {
  def pruneColumns(
      fileSchema: MessageType,
      requiredSchema: Schema,
      useFallbackIds: Boolean): MessageType = {
    val projected = if (useFallbackIds) {
      ParquetSchemaUtil.pruneColumnsFallback(fileSchema, requiredSchema)
    } else {
      ParquetSchemaUtil.pruneColumns(fileSchema, requiredSchema)
    }
    ParquetSchemaProjection.preserveStructValidity(fileSchema, projected, requiredSchema)
  }

  def rowGroupFilter(
      reader: ParquetFileReader,
      requiredSchema: Schema,
      fileSchema: MessageType,
      filter: Expression,
      caseSensitive: Boolean,
      dictFilterTime: GpuMetric): IntPredicate = {
    rowGroupFilter(reader.getRowGroups, requiredSchema, fileSchema, filter, caseSensitive,
      dictFilterTime, NoopMetric, NoopMetric, (block, dictionary) =>
        dictionary.shouldRead(fileSchema, block, reader.getDictionaryReader(block)),
      block => reader.getBloomFilterDataReader(block))
  }

  def rowGroupFilter(
      reader: ParquetFileReader,
      inputFile: IcebergInputFile,
      options: ParquetReadOptions,
      requiredSchema: Schema,
      fileSchema: MessageType,
      filter: Expression,
      caseSensitive: Boolean,
      metrics: Map[String, GpuMetric]): IntPredicate = {
    val dictFilterTime = metrics.getOrElse(ICEBERG_DICT_FILTER_TIME, NoopMetric)
    val bloomLoadTime = metrics.getOrElse(ICEBERG_BLOOM_LOAD_TIME, NoopMetric)
    val bloomLoadCount = metrics.getOrElse(ICEBERG_BLOOM_LOAD_COUNT, NoopMetric)
    val bloomFilterTime = metrics.getOrElse(ICEBERG_BLOOM_FILTER_TIME, NoopMetric)
    val bloomPruned = metrics.getOrElse(ICEBERG_ROW_GROUPS_PRUNED_BY_BLOOM, NoopMetric)
    rowGroupFilter(reader.getRowGroups, requiredSchema, fileSchema, filter, caseSensitive,
      dictFilterTime, bloomFilterTime, bloomPruned, (block, dictionary) => {
        val store: DictionaryPageReadStore = reader.getDictionaryReader(block)
        try {
          dictionary.shouldRead(fileSchema, block, store)
        } finally {
          // Parquet in Iceberg 1.6 has no dictionary-store close contract.
          store match {
            case closeable: AutoCloseable => closeable.close()
            case _ =>
          }
        }
      }, GpuParquetBloomFilterReader.factory(inputFile, bloomLoadTime, bloomLoadCount))
  }

  // The caller owns dictionary lifetime: older Parquet stores have no close method.
  def rowGroupFilter(
      blocks: JList[BlockMetaData],
      requiredSchema: Schema,
      fileSchema: MessageType,
      filter: Expression,
      caseSensitive: Boolean,
      dictFilterTime: GpuMetric,
      bloomFilterTime: GpuMetric,
      bloomPrunedRowGroups: GpuMetric,
      readDictionary: BiPredicate[BlockMetaData, ParquetDictionaryRowGroupFilter],
      blooms: JFunction[BlockMetaData, BloomFilterReader]): IntPredicate = {
    // Older filters treat absent columns as null, ignoring initial defaults. Spark must
    // evaluate these residuals after defaults are materialized, so retain every row group.
    if (hasMissingDefaultFilter(fileSchema, requiredSchema, filter, caseSensitive)) {
      (_: Int) => true
    } else {
      val stats = new ParquetMetricsRowGroupFilter(requiredSchema, filter, caseSensitive)
      val dictionary = new ParquetDictionaryRowGroupFilter(requiredSchema, filter, caseSensitive)
      val bloom = new ParquetBloomRowGroupFilter(requiredSchema, filter, caseSensitive)
      val shouldRead: IntPredicate = (index: Int) => {
        val block = blocks.get(index)
        stats.shouldRead(fileSchema, block) &&
          dictFilterTime.ns {
            readDictionary.test(block, dictionary)
          } && {
            val keep = bloomFilterTime.ns {
              bloom.shouldRead(fileSchema, block, blooms.apply(block))
            }
            if (!keep) {
              bloomPrunedRowGroups += 1L
            }
            keep
          }
      }
      shouldRead
    }
  }

  private[iceberg] def hasMissingDefaultFilter(
      fileSchema: MessageType,
      requiredSchema: Schema,
      filter: Expression,
      caseSensitive: Boolean): Boolean = {
    val defaultFieldIds = Binder.boundReferences(
      requiredSchema.asStruct(), Collections.singletonList(filter), caseSensitive)
      .asScala.filter(id => ShimUtils.hasInitialDefault(requiredSchema.findField(id)))

    if (defaultFieldIds.isEmpty) {
      false
    } else {
      val fileFieldIds = PhysicalParquetSchemaVisitor.fieldIds(fileSchema)
      defaultFieldIds.exists(id => !fileFieldIds.contains(id.intValue()))
    }
  }
}
