/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

import com.nvidia.spark.rapids.parquet.GpuParquetScan

import org.apache.spark.sql.execution.metric.{SQLMetric, SQLMetrics}

trait GpuBatchScanExecMetrics extends GpuExec {
  import GpuMetric._

  def scan: GpuScan

  override def coalesceAfter: Boolean = scan.coalesceAfter

  override def supportsColumnar = true

  override val outputRowsLevel: MetricsLevel = ESSENTIAL_LEVEL
  override val outputBatchesLevel: MetricsLevel = MODERATE_LEVEL
  override lazy val additionalMetrics: Map[String, GpuMetric] = Map(
    GPU_DECODE_TIME -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_GPU_DECODE_TIME),
    GPU_OUTPUT_BATCH_BYTES -> createSizeMetric(MODERATE_LEVEL, DESCRIPTION_GPU_OUTPUT_BATCH_BYTES),
    NUM_COMBINED_FILES -> createMetric(MODERATE_LEVEL, DESCRIPTION_NUM_COMBINED_FILES),
    NUM_COMBINED_READS -> createMetric(MODERATE_LEVEL, DESCRIPTION_NUM_COMBINED_READS),
    BUFFER_TIME -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_BUFFER_TIME),
    FILTER_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_FILTER_TIME),
    SCHEDULE_TIME -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_SCHEDULE_TIME),
    BUFFER_TIME_BUBBLE -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_BUFFER_TIME_BUBBLE),
    FILTER_TIME_BUBBLE -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_FILTER_TIME_BUBBLE),
    SCHEDULE_TIME_BUBBLE -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_SCHEDULE_TIME_BUBBLE),
    OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY),
    JOIN_TIME -> createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_JOIN_TIME),
    ICEBERG_BUILD_ACTION_TIME ->
      createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_ICEBERG_BUILD_ACTION_TIME),
    ICEBERG_POST_PROCESS_TIME ->
      createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_ICEBERG_POST_PROCESS_TIME),
    ICEBERG_DICT_LOAD_TIME ->
      createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_ICEBERG_DICT_LOAD_TIME),
    ICEBERG_DICT_FILTER_TIME ->
      createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_ICEBERG_DICT_FILTER_TIME),
    ICEBERG_BLOOM_LOAD_TIME ->
      createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_ICEBERG_BLOOM_LOAD_TIME),
    ICEBERG_BLOOM_FILTER_TIME ->
      createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_ICEBERG_BLOOM_FILTER_TIME),
    ICEBERG_DV_BYTES ->
      createSizeMetric(MODERATE_LEVEL, DESCRIPTION_ICEBERG_DV_BYTES),
    ICEBERG_DV_POSITIONS ->
      createMetric(MODERATE_LEVEL, DESCRIPTION_ICEBERG_DV_POSITIONS),
    ICEBERG_DV_LOAD_TIME ->
      createNanoTimingMetric(MODERATE_LEVEL, DESCRIPTION_ICEBERG_DV_LOAD_TIME),
  ) ++ fileCacheMetrics ++ parquetRowGroupMetrics ++ scanCustomMetrics

  lazy val fileCacheMetrics: Map[String, GpuMetric] = createFileCacheMetrics()

  // Delta V2 and Iceberg scans don't register these yet, so their row group counts are dropped.
  private lazy val parquetRowGroupMetrics: Map[String, GpuMetric] = scan match {
    case _: GpuParquetScan => createParquetRowGroupMetrics() ++ createHybridScanGdsMetrics()
    case _ => Map.empty
  }

  private lazy val scanCustomMetrics: Map[String, GpuMetric] = {
    scan.supportedCustomMetrics().map { metric =>
      metric.name() -> WrappedGpuMetric(SQLMetrics.createV2CustomMetric(sparkContext, metric))
    }.toMap
  }

  /** Custom metrics backed by the same accumulators exposed through [[metrics]]. */
  private[rapids] lazy val scanCustomSQLMetrics: Map[String, SQLMetric] =
    unwrap(scanCustomMetrics)
}
