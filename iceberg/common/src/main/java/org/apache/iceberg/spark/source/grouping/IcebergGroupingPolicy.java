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

package org.apache.iceberg.spark.source.grouping;

import java.util.List;
import java.util.Optional;

import org.apache.iceberg.ScanTask;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.connector.read.Scan;

/**
 * Keeps the groups that Iceberg planned for the current batch.
 *
 * <p>When used as the fallback for {@link HistoryGroupingPolicy}, this policy supplies the
 * original split size on a history miss. Used alone, it can reuse the batch without asking
 * Iceberg to compute its split size a second time.
 */
final class IcebergGroupingPolicy implements TaskGroupingPolicy {
  @Override
  public long splitSize(
      SparkSession spark, List<? extends ScanTask> tasks, long icebergSplitBytes) {
    return icebergSplitBytes;
  }

  @Override
  public Optional<InputPartition[]> regroup(Scan scan, Batch batch) {
    return Optional.empty();
  }
}
