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

import java.util.Objects;
import java.util.function.BiConsumer;

import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.iceberg.ShimUtils;
import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType;
import scala.collection.immutable.Map;

/**
 * Configures the row-group filter for one Parquet file. {@link #build()} lets the Iceberg shim
 * choose the filter implementation, which borrows the reader for the filter's lifetime.
 */
public final class GpuRowGroupFilterBuilder {
  private GpuParquetFileReader reader;
  private Schema requiredSchema;
  private MessageType fileSchema;
  private Expression filter;
  private boolean caseSensitive;
  private Map<String, GpuMetric> metrics;
  private BiConsumer<String, Long> recordTimeMetric = (name, value) -> { };
  private boolean dictionaryReadSizesSet;
  private int dictHeaderReadBytes;
  private int dictMaxInitialReadBytes;
  private int dictMaxPageBytes;

  public GpuRowGroupFilterBuilder reader(GpuParquetFileReader reader) {
    this.reader = reader;
    return this;
  }

  public GpuRowGroupFilterBuilder requiredSchema(Schema requiredSchema) {
    this.requiredSchema = requiredSchema;
    return this;
  }

  public GpuRowGroupFilterBuilder fileSchema(MessageType fileSchema) {
    this.fileSchema = fileSchema;
    return this;
  }

  public GpuRowGroupFilterBuilder filter(Expression filter) {
    this.filter = filter;
    return this;
  }

  public GpuRowGroupFilterBuilder caseSensitive(boolean caseSensitive) {
    this.caseSensitive = caseSensitive;
    return this;
  }

  /** Scan metrics; the filters only record timing metrics that are registered here. */
  public GpuRowGroupFilterBuilder metrics(Map<String, GpuMetric> metrics) {
    this.metrics = metrics;
    return this;
  }

  /** Receives each filter's accumulated time when the built filter is closed. */
  public GpuRowGroupFilterBuilder recordTimeMetric(BiConsumer<String, Long> recordTimeMetric) {
    this.recordTimeMetric = recordTimeMetric;
    return this;
  }

  /** Dictionary read sizes from the spark.cudf.sql.format.iceberg.read.dictionary.* configs. */
  public GpuRowGroupFilterBuilder dictionaryReadSizes(
      int headerReadBytes, int maxInitialReadBytes, int maxPageBytes) {
    this.dictionaryReadSizesSet = true;
    this.dictHeaderReadBytes = headerReadBytes;
    this.dictMaxInitialReadBytes = maxInitialReadBytes;
    this.dictMaxPageBytes = maxPageBytes;
    return this;
  }

  public GpuParquetFileReader getReader() {
    return reader;
  }

  public Schema getRequiredSchema() {
    return requiredSchema;
  }

  public MessageType getFileSchema() {
    return fileSchema;
  }

  public Expression getFilter() {
    return filter;
  }

  public boolean isCaseSensitive() {
    return caseSensitive;
  }

  public Map<String, GpuMetric> getMetrics() {
    return metrics;
  }

  public BiConsumer<String, Long> getRecordTimeMetric() {
    return recordTimeMetric;
  }

  public int getDictHeaderReadBytes() {
    return dictHeaderReadBytes;
  }

  public int getDictMaxInitialReadBytes() {
    return dictMaxInitialReadBytes;
  }

  public int getDictMaxPageBytes() {
    return dictMaxPageBytes;
  }

  public GpuRowGroupFilter build() {
    Objects.requireNonNull(reader, "reader is required");
    Objects.requireNonNull(requiredSchema, "requiredSchema is required");
    Objects.requireNonNull(fileSchema, "fileSchema is required");
    Objects.requireNonNull(filter, "filter is required");
    Objects.requireNonNull(metrics, "metrics is required");
    Objects.requireNonNull(recordTimeMetric, "recordTimeMetric is required");
    if (!dictionaryReadSizesSet) {
      throw new IllegalStateException("dictionaryReadSizes is required");
    }
    return ShimUtils.rowGroupFilter(this);
  }
}
