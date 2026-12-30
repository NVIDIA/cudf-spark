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
{"spark":["353","401","402","411"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.delta.rapids

import com.nvidia.spark.rapids.RapidsConf
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.delta.hooks.GpuAutoCompactCpuSession
import org.apache.spark.sql.rapids.shims.SparkSessionUtils

class GpuAutoCompactCpuSessionSuite extends AnyFunSuite with BeforeAndAfterAll {
  // Reuse a session that another suite already owns, and stop only a session created here.
  private var ownsSession = false
  private lazy val spark = SparkSession.getDefaultSession.getOrElse {
    ownsSession = true
    SparkSession.builder().master("local[1]").getOrCreate()
  }

  override def afterAll(): Unit = {
    try {
      if (ownsSession) spark.stop()
    } finally {
      super.afterAll()
    }
  }

  // Close the real clone first, as the default release does, so the tests leak nothing.
  private def releaseAndRecord(record: SparkSession => Unit): SparkSession => Unit = { s =>
    SparkSessionUtils.releaseClonedSession(s)
    record(s)
  }

  private def releaseThenThrow(e: Throwable): SparkSession => Unit = { s =>
    SparkSessionUtils.releaseClonedSession(s)
    throw e
  }

  test("body runs on a clone with the plugin disabled and the clone is released") {
    var released: Option[SparkSession] = None
    val before = spark.conf.getOption(RapidsConf.SQL_ENABLED.key)
    val release = releaseAndRecord(s => released = Some(s))
    val seen = GpuAutoCompactCpuSession.run(spark, release) { cpu =>
      assert(cpu ne spark)
      assert(SparkSession.getActiveSession.contains(cpu))
      cpu.conf.get(RapidsConf.SQL_ENABLED.key)
    }
    assert(seen == "false")
    assert(released.exists(_ ne spark))
    assert(spark.conf.getOption(RapidsConf.SQL_ENABLED.key) == before)
  }

  test("release failure does not mask the body failure and is attached as suppressed") {
    val bodyError = new IllegalStateException("compaction failed")
    val releaseError = new RuntimeException("release failed")
    val e = intercept[IllegalStateException] {
      GpuAutoCompactCpuSession.run(spark, releaseThenThrow(releaseError)) { _ =>
        throw bodyError
      }
    }
    assert(e eq bodyError)
    assert(e.getSuppressed.contains(releaseError))
  }

  test("release failure is thrown when the body succeeds") {
    val releaseError = new RuntimeException("release failed")
    val e = intercept[RuntimeException] {
      GpuAutoCompactCpuSession.run(spark, releaseThenThrow(releaseError)) { _ => 1 }
    }
    assert(e eq releaseError)
  }
}
