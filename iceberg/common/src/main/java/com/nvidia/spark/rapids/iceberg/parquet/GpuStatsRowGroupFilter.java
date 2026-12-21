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

package com.nvidia.spark.rapids.iceberg.parquet;

import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.parquet.ParquetMetricsRowGroupFilter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType;

/** Row-group filter backed by Iceberg's Parquet column-statistics evaluator. */
public final class GpuStatsRowGroupFilter implements GpuRowGroupFilter {
  private final MessageType fileSchema;
  private final ParquetMetricsRowGroupFilter stats;

  public GpuStatsRowGroupFilter(
      MessageType fileSchema,
      Schema requiredSchema,
      Expression filter,
      boolean caseSensitive) {
    this.fileSchema = fileSchema;
    this.stats = new ParquetMetricsRowGroupFilter(requiredSchema, filter, caseSensitive);
  }

  @Override
  public boolean shouldRead(BlockMetaData block) {
    return stats.shouldRead(fileSchema, block);
  }
}
