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

/**
 * Which readings size a scan, and how they become one ratio. The scan ranks the readings of its
 * lookup into groups, closest first (see `ScanHistoryKey.groups`); the aggregate picks a group and
 * combines its readings.
 *
 * @param name the name in the configuration
 */
sealed abstract class RatioAggregate(val name: String) {

  /**
   * The ratio and the index of the group it comes from, or None for no ratio (the scan keeps
   * Spark's split): the closest group that has readings, among the first `groups` of them.
   *
   * @param ranked the readings of each group, closest group first, each group newest first
   */
  final def choose(ranked: Seq[Seq[Double]]): Option[(Double, Int)] = {
    val index = ranked.take(groups).indexWhere(_.nonEmpty)
    if (index < 0) None else value(ranked(index)).map((_, index))
  }

  /** How many of the closest groups may give the ratio; by default all. */
  protected def groups: Int = Int.MaxValue

  /** The ratio of one group's readings, newest first, never empty; None for no ratio. */
  protected def value(readings: Seq[Double]): Option[Double]
}

object RatioAggregate {

  /** The newest reading of the closest group. */
  case object Latest extends RatioAggregate("latest") {
    override protected def value(readings: Seq[Double]): Option[Double] = Some(readings.head)
  }

  /** The mean of the closest group's readings. */
  case object Mean extends RatioAggregate("mean") {
    override protected def value(readings: Seq[Double]): Option[Double] =
      Some(readings.sum / readings.size)
  }

  /** The smallest reading, which gives the largest split. */
  case object Min extends RatioAggregate("min") {
    override protected def value(readings: Seq[Double]): Option[Double] = Some(readings.min)
  }

  /** The largest reading, which gives the smallest split, the cautious choice. */
  case object Max extends RatioAggregate("max") {
    override protected def value(readings: Seq[Double]): Option[Double] = Some(readings.max)
  }

  /** The newest reading of the exact group only; with none the scan keeps Spark's split. */
  case object Strict extends RatioAggregate("strict") {
    override protected def groups: Int = 1

    override protected def value(readings: Seq[Double]): Option[Double] = Some(readings.head)
  }

  /** Not implemented yet: the scan always keeps Spark's split. */
  case object Consistent extends RatioAggregate("consistent") {
    override protected def value(readings: Seq[Double]): Option[Double] = None
  }

  val all: Seq[RatioAggregate] = Seq(Latest, Mean, Min, Max, Strict, Consistent)

  /** Each aggregate by its name in the configuration, which only admits these names. */
  val byName: Map[String, RatioAggregate] = all.map(a => a.name -> a).toMap
}
