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

import java.nio.file.Files
import java.time.Duration
import java.util

import com.nvidia.spark.history.MetricStores
import com.nvidia.spark.rapids.HistoryMetricsManager
import org.scalatest.funsuite.AnyFunSuite

/**
 * The scan split lookup against the real local provider and a real SQLite database, wired as the
 * driver plugin wires them: one query, the store returns its readings labelled with their
 * literals and size, the scan ranks them, and finds the reading of an earlier scan.
 */
class ScanSplitLookupEndToEndSuite extends AnyFunSuite {

  private val MiB = 1024L * 1024
  private val Policy = HistoryPolicy(Duration.ofMillis(500), Duration.ofSeconds(5))

  /** The size bucket, `floor(log2(listed bytes))`, of the scans below: 2^30 listed bytes. */
  private val Size = 30L

  private val plan = 0x573590a3b4d841c2L

  private val day1 = PlanKey(plan, 19L)
  private val day2 = PlanKey(plan, 20L)

  /** Recording and lookup over the installed real store. */
  private final class Env(heuristic: ScanSplitHeuristic) {

    /**
     * The lookup as `fileSourceSplit` makes it: the group number from 1 (1 exact, 2 near,
     * 3 related) and the ratio, if any.
     */
    def find(key: PlanKey, size: Long,
        aggregate: RatioAggregate = RatioAggregate.Latest): Option[(Int, Double)] = {
      readings(key, size).flatMap(aggregate.choose)
        .collect { case (ratio, group) if MetricHistory.isUsable(ratio) => (group + 1, ratio) }
    }

    /** The scan's readings, as the store returns them, ranked into its groups. */
    def readings(key: PlanKey, size: Long): Option[Seq[Seq[Double]]] = {
      val historyKey = ScanHistoryKey(key, size)
      heuristic.historyOf.lookup(historyKey.query, ScanHistoryKey.LookupLimit,
        System.currentTimeMillis(), Policy, Some(Duration.ofDays(7))).map(historyKey.groups)
    }

    /** Records `ratio` (asynchronous in the store) and waits until its own key finds it. */
    def record(key: PlanKey, size: Long, ratio: Double): Unit = {
      heuristic.recordAll(ScanContext.forObservation(
        ScanHistoryKey(key, size), 1, () => ReadTotals((ratio * MiB).toLong, MiB, 1L)))
      val deadline = System.nanoTime() + Duration.ofSeconds(10).toNanos
      while (find(key, size) != Some((1, ratio)) && System.nanoTime() < deadline) {
        Thread.sleep(20L)
      }
      assert(find(key, size) == Some((1, ratio)))
      Thread.sleep(5L) // the next reading is newer
    }
  }

  /** Runs `body` against a real store in a new database file of its own. */
  private def withHistory(body: Env => Unit): Unit = {
    val database = Files.createTempFile("scan-split-lookup", ".db")
    val manager = new HistoryMetricsManager
    try {
      val configuration = new util.HashMap[String, String]()
      configuration.put("spark.rapids.sql.history.metrics.local.path", database.toString)
      try {
        manager.initialize(configuration, "application-1", "attempt-1", "26.12.0-test", "local",
          HistoryHeuristics.catalog)
        val heuristic = new ScanSplitHeuristic(() => MetricStores.current())
        heuristic.enable(Policy)
        body(new Env(heuristic))
      } finally {
        manager.shutdown()
      }
    } finally {
      Seq("", "-wal", "-shm", "-journal").foreach { suffix =>
        Files.deleteIfExists(database.resolveSibling(database.getFileName.toString + suffix))
      }
    }
  }

  test("exact: the same plan, literals and size") {
    withHistory { env =>
      env.record(day1, Size, 4.0)
      assert(env.find(day1, Size) == Some((1, 4.0)))
    }
  }

  test("near hits a size bucket above or below and misses two away") {
    withHistory { env =>
      env.record(day1, Size, 4.0)
      assert(env.find(day1, Size + 1) == Some((2, 4.0)))
      assert(env.find(day1, Size - 1) == Some((2, 4.0)))
      assert(env.find(day1, Size + 2).isEmpty && env.find(day1, Size - 2).isEmpty)
    }
  }

  test("related hits with other literals within one bucket, and misses another plan") {
    withHistory { env =>
      env.record(day1, Size, 4.0)
      for (size <- Seq(Size - 1, Size, Size + 1)) {
        assert(env.find(day2, size) == Some((3, 4.0)), s"size=$size")
      }
      assert(env.find(day2, Size + 2).isEmpty && env.find(day2, Size - 2).isEmpty)
      // A different plan finds nothing, even by one bit, whatever its literals and size.
      val plans = Seq(0L, plan ^ 1L, plan + 1, ~plan, plan ^ Long.MinValue)
      for (p <- plans; l <- Seq(day1.literals, day2.literals, PlanKey.NONE);
           size <- Seq(Size - 1, Size, Size + 1)) {
        assert(env.find(PlanKey(p, l), size).isEmpty, s"plan=$p literals=$l size=$size")
      }
    }
  }

  test("group order: exact beats a newer reading of another day, then near beats related") {
    withHistory { env =>
      env.record(day2, Size, 16.0)
      env.record(day1, Size, 4.0) // newer than day 2's
      assert(env.find(day1, Size) == Some((1, 4.0)))
      assert(env.find(day2, Size) == Some((1, 16.0)))
      assert(env.find(day2, Size + 1) == Some((2, 16.0)))
      // Another day has no reading of its own: related takes the newest of the others.
      assert(env.find(PlanKey(plan, 21L), Size) == Some((3, 4.0)))
    }
  }

  test("the store returns every reading once, and the scan ranks each in its closest group") {
    withHistory { env =>
      env.record(day1, Size, 4.0)
      env.record(day1, Size + 1, 5.0)
      env.record(day2, Size, 6.0)
      env.record(day1, Size, 3.0)
      assert(env.readings(day1, Size).contains(Seq(Seq(3.0, 4.0), Seq(5.0), Seq(6.0))))
      assert(env.readings(PlanKey(plan, 21L), Size)
        .contains(Seq(Seq(), Seq(), Seq(3.0, 6.0, 5.0, 4.0))))
      assert(env.readings(PlanKey(plan ^ 1L, 21L), Size).contains(Seq(Seq(), Seq(), Seq())))
    }
  }

  test("extreme hashes work in every group: negative, minimum, maximum, NONE") {
    val keys = Seq(PlanKey(Long.MinValue, 19L), PlanKey(Long.MaxValue, -1L),
      PlanKey(-12345L, Long.MinValue), PlanKey(1L, PlanKey.NONE))
    withHistory { env =>
      keys.zipWithIndex.foreach { case (key, i) => env.record(key, Size, 2.0 + i) }
      keys.zipWithIndex.foreach { case (key, i) =>
        val ratio = 2.0 + i
        assert(env.find(key, Size) == Some((1, ratio)))
        assert(env.find(key, Size + 1) == Some((2, ratio)))
        assert(env.find(PlanKey(key.plan, 777L), Size - 1) == Some((3, ratio)))
        assert(env.find(PlanKey(key.plan ^ 1L, key.literals), Size).isEmpty)
      }
    }
  }

  private val newDay = PlanKey(plan, 999L)

  test("strict uses the exact readings only; mean the closest group's") {
    withHistory { env =>
      env.record(PlanKey(plan, 100L), Size, 3.0)
      env.record(PlanKey(plan, 101L), Size, 4.0)
      assert(env.find(newDay, Size, RatioAggregate.Strict).isEmpty)
      assert(env.find(newDay, Size, RatioAggregate.Mean) == Some((3, 3.5)))
      env.record(newDay, Size, 2.0)
      assert(env.find(newDay, Size, RatioAggregate.Strict) == Some((1, 2.0)))
    }
  }

  test("consistent is not implemented yet: no ratio, so Spark's split") {
    withHistory { env =>
      env.record(newDay, Size, 2.0)
      assert(env.find(newDay, Size, RatioAggregate.Consistent).isEmpty)
    }
  }
}
