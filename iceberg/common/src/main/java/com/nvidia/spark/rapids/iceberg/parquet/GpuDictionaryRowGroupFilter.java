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

import java.util.function.BiConsumer;
import java.util.function.Function;

import com.nvidia.spark.rapids.GpuMetric;
import com.nvidia.spark.rapids.GpuMetric$;
import com.nvidia.spark.rapids.LocalGpuMetric;
import com.nvidia.spark.rapids.NoopMetric$;
import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.parquet.ParquetDictionaryRowGroupFilter;
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.iceberg.shaded.org.apache.parquet.io.ParquetDecodingException;
import org.apache.iceberg.shaded.org.apache.parquet.schema.MessageType;
import scala.Option;
import scala.collection.immutable.Map;

/** Row-group filter backed by Iceberg's dictionary evaluator and per-file timing metrics. */
public final class GpuDictionaryRowGroupFilter implements GpuRowGroupFilter {
  private final MessageType fileSchema;
  private final boolean recordFilterTimer;
  private final boolean recordLoadTimer;
  private final GpuMetric localFilterTime;
  private final GpuMetric localLoadTime;
  private final BiConsumer<String, Long> recordTimeMetric;
  private final ParquetDictionaryRowGroupFilter dictionary;
  private final Function<BlockMetaData, GpuParquetDictionaryPageReadStore> dictionaries;

  public GpuDictionaryRowGroupFilter(
      GpuParquetFileReader reader,
      MessageType fileSchema,
      Schema requiredSchema,
      Expression filter,
      boolean caseSensitive,
      Map<String, GpuMetric> metrics,
      BiConsumer<String, Long> recordTimeMetric,
      int dictHeaderReadBytes,
      int dictMaxInitialReadBytes,
      int dictMaxPageBytes) {
    this.fileSchema = fileSchema;
    this.recordFilterTimer = isTimeMetric(metrics, GpuMetric$.MODULE$.ICEBERG_DICT_FILTER_TIME());
    this.recordLoadTimer = isTimeMetric(metrics, GpuMetric$.MODULE$.ICEBERG_DICT_LOAD_TIME());
    // GpuMetric timers hold mutable state, so each file needs its own LocalGpuMetric. Filter
    // time excludes load time, so a load timer is kept whenever filter time is recorded.
    this.localFilterTime = recordFilterTimer ? new LocalGpuMetric() : NoopMetric$.MODULE$;
    this.localLoadTime =
        recordFilterTimer || recordLoadTimer ? new LocalGpuMetric() : NoopMetric$.MODULE$;
    this.recordTimeMetric = recordTimeMetric;
    this.dictionary = new ParquetDictionaryRowGroupFilter(requiredSchema, filter, caseSensitive);
    this.dictionaries = reader.getDictionaryReaders(
        localLoadTime, dictHeaderReadBytes, dictMaxInitialReadBytes, dictMaxPageBytes);
  }

  private static boolean isTimeMetric(Map<String, GpuMetric> metrics, String name) {
    Option<GpuMetric> metric = metrics.get(name);
    return metric.isDefined() && GpuMetric$.MODULE$.isTimeMetric(metric.get());
  }

  @Override
  public boolean shouldRead(BlockMetaData block) {
    long startNs = recordFilterTimer ? System.nanoTime() : 0L;
    long loadNs = localLoadTime.value();
    try (GpuParquetDictionaryPageReadStore store = dictionaries.apply(block)) {
      try {
        return dictionary.shouldRead(fileSchema, block, store);
      } catch (ParquetDecodingException failure) {
        // Keep the row group when a dictionary page cannot be loaded, including pages above
        // maxPageBytes; corrupt data pages still fail when they are read.
        return true;
      }
    } finally {
      if (recordFilterTimer) {
        localFilterTime.add(System.nanoTime() - startNs - (localLoadTime.value() - loadNs));
      }
    }
  }

  @Override
  public void close() {
    if (recordFilterTimer) {
      recordTimeMetric.accept(GpuMetric$.MODULE$.ICEBERG_DICT_FILTER_TIME(),
          localFilterTime.value());
    }
    if (recordLoadTimer) {
      recordTimeMetric.accept(GpuMetric$.MODULE$.ICEBERG_DICT_LOAD_TIME(), localLoadTime.value());
    }
  }
}
