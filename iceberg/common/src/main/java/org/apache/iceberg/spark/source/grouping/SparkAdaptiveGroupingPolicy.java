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

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import com.nvidia.spark.rapids.iceberg.ShimUtils;
import com.nvidia.spark.rapids.perf.ScanSplitHeuristic;
import org.apache.iceberg.BaseScanTaskGroup;
import org.apache.iceberg.DataFile;
import org.apache.iceberg.DeleteFile;
import org.apache.iceberg.FileFormat;
import org.apache.iceberg.FileScanTask;
import org.apache.iceberg.MergeableScanTask;
import org.apache.iceberg.ScanTask;
import org.apache.iceberg.ScanTaskGroup;
import org.apache.iceberg.expressions.ExpressionUtil;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.internal.SQLConf;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Groups the Parquet ranges selected by Iceberg using Spark's file scan sizing and packing.
 *
 * <p>The policy retains only the scan settings. Each call sizes the files that survived
 * pruning, joins compatible ranges of the same file and packs ranges across files. Iceberg
 * has already chosen the range boundaries, so an oversized range stays in its own group.
 */
final class SparkAdaptiveGroupingPolicy implements TaskGroupingPolicy, Serializable {
  private static final long serialVersionUID = 1L;
  private static final Logger LOG = LoggerFactory.getLogger(SparkAdaptiveGroupingPolicy.class);

  private final long maxPartitionBytes;
  private final long openCostBytes;
  private final long minPartitionNum;

  /**
   * Captures Spark's file scan settings once without retaining the session.
   *
   * @param spark session that created the scan
   */
  SparkAdaptiveGroupingPolicy(SparkSession spark) {
    SQLConf conf = spark.sessionState().conf();
    this.maxPartitionBytes = conf.filesMaxPartitionBytes();
    this.openCostBytes = conf.filesOpenCostInBytes();
    this.minPartitionNum = ScanSplitHeuristic.minPartitionNum(spark);
  }

  @Override
  public InputPartition[] regroup(InputPartition[] partitions) {
    if (partitions.length == 0) {
      return partitions;
    }

    List<FileScanTask> ranges = new ArrayList<>();
    Set<String> files = new HashSet<>();
    long totalBytes = 0L;
    for (InputPartition partition : partitions) {
      // Iceberg's block and executor locations describe the original groups.
      if (partition.preferredLocations().length != 0) {
        return partitions;
      }
      for (ScanTask task : GpuSparkScanAccess.taskGroup(partition).tasks()) {
        if (!task.isFileScanTask()) {
          return partitions;
        }
        FileScanTask range = task.asFileScanTask();
        DataFile file = range.file();
        if (file.format() != FileFormat.PARQUET) {
          return partitions;
        }
        ranges.add(range);

        // Spark sizes the scan before splitting files. Count each physical file once, even
        // when several ranges refer to it or several data files share a delete file.
        if (files.add(ShimUtils.locationOf(file))) {
          totalBytes += file.fileSizeInBytes() + openCostBytes;
        }
        for (DeleteFile delete : range.deletes()) {
          if (files.add(ShimUtils.locationOf(delete))) {
            totalBytes += delete.fileSizeInBytes() + openCostBytes;
          }
        }
      }
    }

    long targetBytes = Math.min(maxPartitionBytes, Math.max(openCostBytes,
        totalBytes / minPartitionNum));
    if (ranges.isEmpty() || targetBytes <= 0) {
      return partitions;
    }

    int originalCount = ranges.size();
    coalesceRanges(ranges, targetBytes, GpuSparkScanAccess.isCaseSensitive(partitions[0]));
    List<ScanTaskGroup<ScanTask>> groups = packRanges(ranges, targetBytes);
    LOG.debug("GPU Iceberg scan grouped {} ranges into {} ranges and {} partitions, target={}",
        originalCount, ranges.size(), groups.size(), targetBytes);
    return GpuSparkScanAccess.regroupPartitions(partitions[0], groups);
  }

  /** Find adjacent ranges even when Iceberg placed them in different groups. */
  private static void coalesceRanges(
      List<FileScanTask> ranges, long targetBytes, boolean caseSensitive) {
    ranges.sort(Comparator.comparing((FileScanTask task) -> ShimUtils.locationOf(task.file()))
        .thenComparingLong(FileScanTask::start));

    int last = 0;
    for (int i = 1; i < ranges.size(); i++) {
      FileScanTask previous = ranges.get(last);
      FileScanTask next = ranges.get(i);
      if (canCoalesce(previous, next, targetBytes, caseSensitive)) {
        MergeableScanTask<?> mergeable = (MergeableScanTask<?>) previous;
        ranges.set(last, (FileScanTask) mergeable.merge(next));
      } else {
        last++;
        ranges.set(last, next);
      }
    }
    ranges.subList(last + 1, ranges.size()).clear();
  }

  private static boolean canCoalesce(
      FileScanTask left, FileScanTask right, long targetBytes, boolean caseSensitive) {
    // Iceberg's merge keeps the left task's metadata. Both ranges must have the same
    // residual and deletes, and the shared delete bytes count only once in the merged task.
    return left.sizeBytes() <= targetBytes - right.length()
        && left.start() + left.length() == right.start()
        && left instanceof MergeableScanTask
        && ((MergeableScanTask<?>) left).canMerge(right)
        && left.file().equals(right.file())
        && left.spec().equals(right.spec())
        && left.deletes().equals(right.deletes())
        && ExpressionUtil.equivalent(left.residual(), right.residual(),
            left.spec().schema().asStruct(), caseSensitive);
  }

  /** Spark FilePartition uses next-fit decreasing, with no backfilling of earlier groups. */
  private List<ScanTaskGroup<ScanTask>> packRanges(List<FileScanTask> ranges, long targetBytes) {
    // The stable sort preserves path and offset order for equal-sized ranges.
    ranges.sort(Comparator.comparingLong(FileScanTask::sizeBytes).reversed());

    List<ScanTaskGroup<ScanTask>> groups = new ArrayList<>();
    List<ScanTask> group = new ArrayList<>();
    long groupBytes = 0L;
    for (FileScanTask range : ranges) {
      long rangeBytes = range.sizeBytes();
      if (!group.isEmpty() && rangeBytes > targetBytes - groupBytes) {
        groups.add(new BaseScanTaskGroup<>(group));
        group = new ArrayList<>();
        groupBytes = 0L;
      }
      group.add(range);
      // Charge the incoming data and delete files' open costs only after testing the fit.
      groupBytes += rangeBytes + range.filesCount() * openCostBytes;
    }
    if (!group.isEmpty()) {
      groups.add(new BaseScanTaskGroup<>(group));
    }
    return groups;
  }
}
