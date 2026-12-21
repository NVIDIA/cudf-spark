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

package com.nvidia.spark.rapids.gsm.metrics

import java.util.logging.{Handler, Level, Logger, LogRecord}

import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

/** GsmCompressionStats logs [GSM_WRITE_COST] once per removed shuffle, with its totals and its
 *  most expensive maps, and [GSM_COMP_SHUFFLE] while a shuffle is written. */
class GsmCompressionStatsSuite extends AnyFunSuite {

  private val MiB = 1L << 20

  /** Run {@code body} and return the INFO lines GsmCompressionStats logged. */
  private def logged(body: => Unit): Seq[String] = {
    val logger = Logger.getLogger(classOf[GsmCompressionStats].getName)
    val lines = ArrayBuffer[String]()
    val handler = new Handler {
      override def publish(r: LogRecord): Unit = lines.synchronized { lines += r.getMessage }
      override def flush(): Unit = {}
      override def close(): Unit = {}
    }
    val oldLevel = logger.getLevel
    logger.setLevel(Level.INFO)
    logger.addHandler(handler)
    try body finally {
      logger.removeHandler(handler)
      logger.setLevel(oldLevel)
    }
    lines.synchronized(lines.toList)
  }

  private def field(line: String, name: String): String =
    raw"\b$name=(\S+)".r.findFirstMatchIn(line).map(_.group(1)).getOrElse(
      fail(s"no $name= in $line"))

  test("removeShuffle logs the shuffle's totals and top maps once") {
    val stats = new GsmCompressionStats(200L)
    val lines = logged {
      // Map 7: two batches. Map 9: one batch with the larger compress time.
      stats.recordMapWriteCost("application_1_0042", 3, 7L, 200, 10, 1, 4, 2, 100 * MiB, 40 * MiB)
      stats.recordMapWriteCost("application_1_0042", 3, 7L, 200, 20, 2, 8, 3, 100 * MiB, 40 * MiB)
      stats.recordMapWriteCost("application_1_0042", 3, 9L, 100, 50, 5, 30, 6, 50 * MiB, 30 * MiB)
      stats.removeShuffle("application_1_0042", 3)
      stats.removeShuffle("application_1_0042", 3)
    }
    val cost = lines.filter(_.startsWith("[GSM_WRITE_COST]"))
    assert(cost.size === 1)
    val c = cost.head
    assert(field(c, "appTail") === "0042")
    assert(field(c, "shuffle") === "3")
    assert(field(c, "maps") === "2")
    assert(field(c, "batches") === "3")
    assert(field(c, "partitions") === "500")
    assert(field(c, "rawMiB") === "250")
    assert(field(c, "compMiB") === "110")
    assert(field(c, "ratioPermille") === "440")
    assert(field(c, "compMsSum") === "80")
    assert(field(c, "codecMsSum") === "42")
    assert(field(c, "fileWriteMsSum") === "11")
    assert(field(c, "queueMsSum") === "8")

    // Most expensive map first: map 9 (50 ms) before map 7 (30 ms).
    assert(c.contains(" map=9:batches=1,compMs=50,codecMs=30,fileWriteMs=6,rawMiB=50,compMiB=30"))
    assert(c.indexOf(" map=9:") < c.indexOf(" map=7:batches=2,compMs=30"))

    // The first batch of the shuffle also logs its progress line.
    assert(lines.count(_.startsWith("[GSM_COMP_SHUFFLE]")) === 1)
  }

  test("removeApp logs each of the app's shuffles and only those") {
    val stats = new GsmCompressionStats(200L)
    val lines = logged {
      stats.recordMapWriteCost("app_a", 1, 1L, 10, 1, 0, 1, 0, MiB, MiB)
      stats.recordMapWriteCost("app_a", 2, 1L, 10, 1, 0, 1, 0, MiB, MiB)
      stats.recordMapWriteCost("app_b", 1, 1L, 10, 1, 0, 1, 0, MiB, MiB)
      stats.removeApp("app_a")
    }
    val cost = lines.filter(_.startsWith("[GSM_WRITE_COST]"))
    assert(cost.map(l => (field(l, "app"), field(l, "shuffle"))).toSet ===
      Set(("app_a", "1"), ("app_a", "2")))
    val later = logged(stats.removeShuffle("app_b", 1))
    assert(later.count(_.startsWith("[GSM_WRITE_COST]")) === 1)
  }

  test("a shuffle with no batches logs nothing") {
    val stats = new GsmCompressionStats(200L)
    assert(logged(stats.removeShuffle("app", 5)).isEmpty)
  }
}
