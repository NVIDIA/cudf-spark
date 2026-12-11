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

import java.util.Collections
import java.util.function.IntPredicate

import scala.collection.JavaConverters._

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import org.apache.iceberg.Schema
import org.apache.iceberg.expressions.{Binder, Expression}
import org.apache.iceberg.parquet.{ParquetBloomRowGroupFilter, ParquetDictionaryRowGroupFilter, ParquetMetricsRowGroupFilter, ParquetSchemaUtil}
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.ParquetFileReader
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException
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
      inputFile: IcebergInputFile,
      options: ParquetReadOptions,
      requiredSchema: Schema,
      fileSchema: MessageType,
      filter: Expression,
      caseSensitive: Boolean,
      dictFilterTime: GpuMetric,
      dictLoadTime: GpuMetric,
      bloomFilterTime: GpuMetric,
      bloomLoadTime: GpuMetric,
      dictHeaderReadBytes: Int,
      dictMaxInitialReadBytes: Int,
      dictMaxPageBytes: Int): IntPredicate = {
    // Older filters treat absent columns as null, ignoring initial defaults. Spark must
    // evaluate these residuals after defaults are materialized, so retain every row group.
    if (hasMissingDefaultFilter(fileSchema, requiredSchema, filter, caseSensitive)) {
      (_: Int) => true
    } else {
      val stats = new ParquetMetricsRowGroupFilter(requiredSchema, filter, caseSensitive)
      val dictionary = new ParquetDictionaryRowGroupFilter(requiredSchema, filter, caseSensitive)
      val bloom = new ParquetBloomRowGroupFilter(requiredSchema, filter, caseSensitive)
      val dictionaries = GpuParquetDictionaryPageReadStore.factory(inputFile, options,
        dictLoadTime, dictHeaderReadBytes, dictMaxInitialReadBytes, dictMaxPageBytes)
      val blooms = GpuParquetBloomFilterReader.factory(inputFile, bloomLoadTime)
      val blocks = reader.getRowGroups
      val shouldRead: IntPredicate = (index: Int) => {
        val block = blocks.get(index)
        stats.shouldRead(fileSchema, block) &&
          dictFilterTime.ns(Seq(dictLoadTime)) {
            withResource(dictionaries.apply(block)) { store =>
              try {
                dictionary.shouldRead(fileSchema, block, store)
              } catch {
                // Keep the row group when a dictionary page cannot be loaded, including pages
                // above maxPageBytes; corrupt data pages still fail when they are read.
                case _: ParquetDecodingException => true
              }
            }
          } &&
          bloomFilterTime.ns(Seq(bloomLoadTime)) {
            bloom.shouldRead(fileSchema, block, blooms.apply(block))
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
