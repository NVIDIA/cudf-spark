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
import org.scalatest.concurrent.Eventually._
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.SpanSugar._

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
     * The lookup as `fileSourceSplit` makes it: the number from 1 of the closest query that
     * finds a reading (1 exact, 2 near, 3 related) and its ratio, if any.
     */
    def find(key: PlanKey, size: Long): Option[(Int, Double)] =
      readings(key, size).flatMap { results =>
        val closest = results.indexWhere(_.nonEmpty)
        if (closest < 0) None else Some((closest + 1, results(closest).head))
      }

    /** The newest reading of each of the scan's queries, as the store returns them. */
    def readings(key: PlanKey, size: Long): Option[Seq[Seq[Double]]] =
      heuristic.historyOf.lookup(ScanHistoryKey(key, size).queries, 1,
        System.currentTimeMillis(), Policy, Some(Duration.ofDays(7)))
        .map(_.map(_.map(_.value())))

    private var nextMs = System.currentTimeMillis() - Duration.ofHours(1).toMillis

    /** Records `ratio` (asynchronous in the store) and waits until its own key finds it. */
    def record(key: PlanKey, size: Long, ratio: Double): Unit = {
      nextMs += 1
      heuristic.recordAll(ScanContext.forObservation(
        ScanHistoryKey(key, size), 1, () => ReadTotals((ratio * MiB).toLong, MiB, 1L)), nextMs)
      eventually(timeout(10.seconds), interval(20.millis)) {
        assert(find(key, size) == Some((1, ratio)))
      }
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

  test("each query returns its newest matching reading, in one call") {
    withHistory { env =>
      env.record(day1, Size, 4.0)
      env.record(day1, Size + 1, 5.0)
      env.record(day2, Size, 6.0)
      env.record(day1, Size, 3.0)
      // Related matches any literals, so its newest reading is day 1's exact one.
      assert(env.readings(day1, Size).contains(Seq(Seq(3.0), Seq(5.0), Seq(3.0))))
      assert(env.readings(PlanKey(plan, 21L), Size).contains(Seq(Seq(), Seq(), Seq(3.0))))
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
}
