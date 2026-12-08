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

package org.apache.spark.sql.rapids

import com.nvidia.spark.rapids.{LogCaptureUtils, RapidsConf}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/** What an application logs, or fails with, at startup for its RAPIDS shuffle mode. */
class ShuffleModeStartupSuite extends AnyFunSuite {
  private val modeKey = RapidsConf.SHUFFLE_MANAGER_MODE.key

  /** The one startup line of a shuffle manager built with `settings`. */
  private def startupLine(isDriver: Boolean, settings: (String, String)*): String = {
    val conf = new SparkConf(loadDefaults = false).setAll(settings)
    val lines = LogCaptureUtils.captureLogsFrom(
        Seq(classOf[RapidsShuffleInternalManagerBase].getName)) {
      // the transport and the server are lazy, so this starts neither
      new RapidsShuffleInternalManagerBase(conf, isDriver)
    }.filter(_.startsWith("Rapids Shuffle Plugin"))
    assertResult(1, lines.mkString("\n"))(lines.length)
    lines.head
  }

  test("UCX mode on a local master logs that it starts no transport") {
    val line = startupLine(isDriver = true, "spark.master" -> "local[2]", modeKey -> "UCX")
    assert(line.contains("Transport not started (a local master reads every block locally)"),
      line)
  }

  test("UCX mode on a cluster logs the transport that remote fetches use") {
    // the driver logs it too, though only the executors start the transport
    Seq(true, false).foreach { isDriver =>
      val line = startupLine(isDriver, "spark.master" -> "spark://host:7077", modeKey -> "UCX")
      assert(line.contains("Transport enabled (remote fetches will use " +
        s"${RapidsConf.SHUFFLE_TRANSPORT_CLASS_NAME.defaultValue})."), line)
    }
  }

  test("a disabled RAPIDS shuffle logs that shuffles use Spark's sort shuffle") {
    Seq("UCX", "MULTITHREADED").foreach { mode =>
      val line = startupLine(isDriver = true, "spark.master" -> "local[2]", modeKey -> mode,
        RapidsConf.SHUFFLE_MANAGER_ENABLED.key -> "false")
      assert(line.startsWith("Rapids Shuffle Plugin disabled"), line)
      assert(line.contains("shuffles use Spark's sort shuffle"), line)
    }
  }

  Seq(modeKey, RapidsConf.SHUFFLE_MANAGER_MODE.legacyKey).foreach { key =>
    test(s"$key=CACHE_ONLY stops an application that does not use the RAPIDS shuffle manager") {
      TrampolineUtil.cleanupAnyExistingSession()
      val builder = SparkSession.builder()
        .master("local[1]")
        .appName(classOf[ShuffleModeStartupSuite].getSimpleName)
        .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
        // Spark's own shuffle, which Spark 4 would otherwise replace with the RAPIDS one
        .config("spark.shuffle.manager", "sort")
        .config(key, "CACHE_ONLY")
      val e = try {
        intercept[IllegalArgumentException](builder.getOrCreate())
      } finally {
        TrampolineUtil.cleanupAnyExistingSession()
      }
      // the current key, whichever name the application set
      assert(e.getMessage.startsWith(s"The CACHE_ONLY value of $modeKey was removed."),
        e.getMessage)
      assert(e.getMessage.contains("On a local[N] master, use UCX instead"), e.getMessage)
    }
  }
}
