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

/*** spark-rapids-shim-json-lines
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.shuffle;

import com.nvidia.spark.rapids.ShimLoader;
import org.apache.spark.ShuffleDependency;
import org.apache.spark.SparkConf;
import org.apache.spark.TaskContext;

/**
 * Spark loads this class and the entry point from the jar root. Keep the Spark 5 interface
 * here, not in the cross-version blocking proxy: SparkEnv routes by dependency type and
 * only the blocking manager owns a block resolver.
 */
public abstract class RapidsPipelinedShuffleManagerBase implements PipelinedShuffleManager {
  private final PipelinedShuffleManager delegate;

  protected RapidsPipelinedShuffleManagerBase(SparkConf conf, boolean isDriver) {
    this((PipelinedShuffleManager) ShimLoader.newInternalPipelinedShuffleManager(conf, isDriver));
  }

  RapidsPipelinedShuffleManagerBase(PipelinedShuffleManager delegate) {
    this.delegate = delegate;
  }

  @Override
  public <K, V, C> ShuffleHandle registerShuffle(
      int shuffleId, ShuffleDependency<K, V, C> dependency) {
    return delegate.registerShuffle(shuffleId, dependency);
  }

  @Override
  public <K, V> ShuffleWriter<K, V> getWriter(
      ShuffleHandle handle, long mapId, TaskContext context, ShuffleWriteMetricsReporter metrics) {
    return delegate.getWriter(handle, mapId, context, metrics);
  }

  @Override
  public <K, C> ShuffleReader<K, C> getReader(
      ShuffleHandle handle, int startMapIndex, int endMapIndex, int startPartition,
      int endPartition, TaskContext context, ShuffleReadMetricsReporter metrics) {
    return delegate.getReader(handle, startMapIndex, endMapIndex,
        startPartition, endPartition, context, metrics);
  }

  @Override
  public boolean unregisterShuffle(int shuffleId) {
    return delegate.unregisterShuffle(shuffleId);
  }

  @Override
  public boolean usesStreamingShuffleOutputTracker() {
    return delegate.usesStreamingShuffleOutputTracker();
  }

  @Override
  public boolean requiresDetachedRecords() {
    return delegate.requiresDetachedRecords();
  }

  @Override
  public boolean supportsLiveReducePartitionHints() {
    return delegate.supportsLiveReducePartitionHints();
  }

  @Override
  public boolean holdsShuffle(int shuffleId) {
    return delegate.holdsShuffle(shuffleId);
  }

  @Override
  public void startRun(int epoch) {
    delegate.startRun(epoch);
  }

  @Override
  public void endRun(int epoch) {
    delegate.endRun(epoch);
  }

  @Override
  public void stop() {
    delegate.stop();
  }
}
