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

package com.nvidia.spark.rapids.perf

import java.time.Duration

import com.nvidia.spark.history.{DimensionSpec, DimValue, Retention}

import org.apache.spark.SparkContext
import org.apache.spark.util.LongAccumulator

/**
 * Decode expansion: GPU output batch bytes / on-disk bytes of the scan's planned files. One
 * observation per completed scan, stamped at SQL execution end.
 *
 * Dimensions, see `ScanHistoryKey`: `plan` and `literals`, the two hashes of a `PlanKey`, and
 * `size`, the base 2 logarithm of the listed bytes, rounded down. Compared as exact values, so
 * decide and observe must derive them identically.
 */
object ScanExpansionRatio extends HistoryMetric {

  override val id: Int = 1

  override val name: String = "scan.decode_expansion_ratio"

  override val version: Int = 1

  /** The name of the dimension that holds `PlanKey.plan`, a LONG. */
  val planDimension: String = "plan"

  /** The name of the dimension that holds `PlanKey.literals`, a LONG. */
  val literalsDimension: String = "literals"

  /** The name of the dimension that holds the size bucket, a LONG. */
  val sizeDimension: String = "size"

  override val dimensions: Seq[DimensionSpec] = Seq(
    new DimensionSpec(planDimension, DimValue.Kind.LONG),
    new DimensionSpec(literalsDimension, DimValue.Kind.LONG),
    new DimensionSpec(sizeDimension, DimValue.Kind.LONG))

  override val retention: Retention = new Retention(Duration.ofDays(7), Duration.ofDays(14))
}

/**
 * What a scan's tasks read, over every read to the end: the decoded bytes, the on-disk bytes of
 * the splits read, and how many splits that is.
 */
final case class ReadTotals(decodedBytes: Long, listedBytes: Long, splitsRead: Long)

/**
 * Running totals of a scan's tasks in Spark's own accumulators, so the size does not grow with
 * the number of tasks.
 */
final class SplitTotals(
    decoded: LongAccumulator,
    listed: LongAccumulator,
    finished: LongAccumulator) extends Serializable {

  /** Counts one split read to the end: `listedBytes` on disk, `decodedBytes` decoded. */
  def add(decodedBytes: Long, listedBytes: Long): Unit = {
    decoded.add(decodedBytes)
    listed.add(listedBytes)
    finished.add(1L)
  }

  /** Returns and clears the totals atomically. */
  def drain(): ReadTotals = synchronized {
    val totals = ReadTotals(decoded.sum, listed.sum, finished.sum)
    decoded.reset()
    listed.reset()
    finished.reset()
    totals
  }
}

object SplitTotals {
  def create(sc: SparkContext): SplitTotals =
    new SplitTotals(sc.longAccumulator, sc.longAccumulator, sc.longAccumulator)
}
