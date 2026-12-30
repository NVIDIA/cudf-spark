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
import org.apache.iceberg.FileFormat;
import org.apache.iceberg.FileScanTask;
import org.apache.iceberg.MergeableScanTask;
import org.apache.iceberg.ScanTask;
import org.apache.iceberg.ScanTaskGroup;
import org.apache.iceberg.expressions.ExpressionUtil;
import org.apache.iceberg.spark.source.GpuSparkScanAccess;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.connector.read.Batch;
import org.apache.spark.sql.connector.read.InputPartition;
import org.apache.spark.sql.internal.SQLConf;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Groups the Parquet ranges selected by Iceberg using Spark's file scan sizing and packing.
 *
 * <p>Iceberg has already chosen the range boundaries. The policy can join compatible ranges
 * of the same file and pack ranges across files, but cannot subdivide an oversized range.
 */
public final class SparkAdaptiveGroupingPolicy implements TaskGroupingPolicy {
  private static final Logger LOG = LoggerFactory.getLogger(SparkAdaptiveGroupingPolicy.class);
  private final Batch batch;
  private final Settings settings;

  /** Spark file scan settings shared by all batches of a scan. */
  public static final class Settings implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final String MAX_PARTITION_NUM = "spark.sql.files.maxPartitionNum";

    /** Upper bound on the initial target, before rescaling. */
    private final long maxPartitionBytes;
    /** Cost of opening a data file, expressed in bytes. */
    private final long openCostBytes;
    /** Suggested minimum or the session's default scan parallelism. */
    private final long minPartitionNum;
    /** Suggested maximum, or Integer.MAX_VALUE when rescaling is disabled. */
    private final int maxPartitionNum;

    /**
     * Captures the settings without retaining the session.
     *
     * @param spark session that created the scan
     */
    public Settings(SparkSession spark) {
      SQLConf conf = spark.sessionState().conf();
      maxPartitionBytes = conf.filesMaxPartitionBytes();
      openCostBytes = conf.filesOpenCostInBytes();
      minPartitionNum = ScanSplitHeuristic.minPartitionNum(spark);
      // Spark registered this optional setting in 3.5. Ignore unknown keys on older releases.
      String max = conf.isModifiable(MAX_PARTITION_NUM)
          ? conf.getConfString(MAX_PARTITION_NUM, null) : null;
      maxPartitionNum = max == null ? Integer.MAX_VALUE : Integer.parseInt(max.trim());
    }
  }

  /**
   * Binds a batch to the scan's file settings.
   *
   * @param batch Iceberg batch for the current filters
   * @param settings file scan settings for the session
   */
  SparkAdaptiveGroupingPolicy(Batch batch, Settings settings) {
    this.batch = batch;
    this.settings = settings;
  }

  @Override
  public InputPartition[] planInputPartitions() {
    InputPartition[] partitions = batch.planInputPartitions();
    try {
      return regroup(partitions);
    } catch (RuntimeException e) {
      TaskGroupPlanner.logFailure(e);
      return partitions;
    }
  }

  private InputPartition[] regroup(InputPartition[] partitions) {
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

        // Size each selected data file once. Delete files can be shared across ranges
        // and a Puffin file may contain deletion vectors for many unrelated data files.
        if (files.add(ShimUtils.locationOf(file))) {
          totalBytes += file.fileSizeInBytes() + settings.openCostBytes;
        }
      }
    }

    long targetBytes = Math.min(settings.maxPartitionBytes, Math.max(settings.openCostBytes,
        totalBytes / settings.minPartitionNum));
    if (ranges.isEmpty() || targetBytes <= 0) {
      return partitions;
    }

    int originalCount = ranges.size();
    coalesceRanges(ranges, targetBytes, GpuSparkScanAccess.isCaseSensitive(partitions[0]));
    // Stable sorting preserves path and offset order for equal-sized ranges on both passes.
    ranges.sort(Comparator.comparingLong(FileScanTask::length).reversed());
    List<ScanTaskGroup<ScanTask>> groups = packRanges(ranges, targetBytes);
    if (groups.size() > settings.maxPartitionNum) {
      // Like Spark FilePartition, retry once with a larger target, keeping the same ranges.
      long packedBytes = 0L;
      for (FileScanTask range : ranges) {
        packedBytes = Math.addExact(packedBytes, range.length() + settings.openCostBytes);
      }
      targetBytes = 1 + (packedBytes - 1) / settings.maxPartitionNum;
      groups = packRanges(ranges, targetBytes);
    }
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
    // residual and deletes even though only the data ranges contribute to the target.
    return left.length() <= targetBytes - right.length()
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
    List<ScanTaskGroup<ScanTask>> groups = new ArrayList<>();
    List<ScanTask> group = new ArrayList<>();
    long groupBytes = 0L;
    for (FileScanTask range : ranges) {
      long rangeBytes = range.length();
      if (!group.isEmpty() && rangeBytes > targetBytes - groupBytes) {
        groups.add(new BaseScanTaskGroup<>(group));
        group = new ArrayList<>();
        groupBytes = 0L;
      }
      group.add(range);
      // Spark charges one open cost per data range after checking whether it fits.
      groupBytes += rangeBytes + settings.openCostBytes;
    }
    if (!group.isEmpty()) {
      groups.add(new BaseScanTaskGroup<>(group));
    }
    return groups;
  }
}
