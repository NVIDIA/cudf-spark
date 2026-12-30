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

package com.nvidia.spark.rapids

import java.io.ByteArrayOutputStream

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.internal.SQLConf

class RapidsConfSuite extends AnyFunSuite {

  test("Codec workspace accounting defaults on and accepts canonical and legacy switches") {
    val entry = RapidsConf.SHUFFLE_MULTITHREADED_CODEC_WORKSPACE_ACCOUNTING_ENABLED
    assert(entry.isInternal)
    val help = new ByteArrayOutputStream()
    Console.withOut(help) {
      entry.help(asTable = true)
    }
    assert(help.size() == 0)
    val key = "spark.cudf.shuffle.multiThreaded.codecWorkspaceAccounting.enabled"
    val legacy = "spark.rapids.shuffle.multiThreaded.codecWorkspaceAccounting.enabled"
    assert(new RapidsConf(Map.empty[String, String])
      .shuffleMultiThreadedCodecWorkspaceAccountingEnabled)
    assert(!new RapidsConf(Map(key -> "false"))
      .shuffleMultiThreadedCodecWorkspaceAccountingEnabled)
    assert(!new RapidsConf(Map(legacy -> "false"))
      .shuffleMultiThreadedCodecWorkspaceAccountingEnabled)
    assert(new RapidsConf(Map(key -> "true", legacy -> "false"))
      .shuffleMultiThreadedCodecWorkspaceAccountingEnabled)
  }

  for (strategy <- Seq("INNER_SORT_WITH_POST", "inner_sort_with_post", "Inner_Sort_With_Post")) {
    test(s"join strategy $strategy aliases INNER_HASH_WITH_POST") {
      val key = RapidsConf.JOIN_STRATEGY.key
      val targetSize = 1024L
      val expected = new RapidsConf(Map(key -> "INNER_HASH_WITH_POST"))
        .getJoinOptions(targetSize)

      assert(new RapidsConf(Map(key -> strategy)).getJoinOptions(targetSize) == expected)

      val sqlConf = new SQLConf()
      sqlConf.setConfString(key, strategy)
      assert(RapidsConf.getJoinOptions(sqlConf, targetSize) == expected)
    }
  }

  test("config version metadata is included in table help") {
    var registered: Option[ConfEntry[_]] = None
    val entry = new ConfBuilder("spark.rapids.test.versioned", e => registered = Some(e))
      .doc("test doc")
      .sinceVersion("26.08")
      .stringConf
      .createWithDefault("enabled")

    assert(registered.contains(entry))
    // A legacy name passed to the builder is registered under its canonical name.
    assertResult("spark.cudf.test.versioned")(entry.key)
    assertResult("26.08")(entry.versionInfo.sinceVersion)

    val out = new ByteArrayOutputStream()
    Console.withOut(out) {
      entry.help(asTable = true)
    }

    assertResult(
      "<a name=\"test.versioned\"></a>spark.cudf.test.versioned|" +
        "test doc|enabled|Runtime|26.08\n") {
      out.toString("UTF-8")
    }
  }

  test("config version metadata defaults to history lookup") {
    val entry = new ConfBuilder("spark.rapids.sql.enabled", _ => ())
      .doc("test doc")
      .booleanConf
      .createWithDefault(false)

    assertResult("0.1.0")(entry.versionInfo.sinceVersion)
  }

  test("unknown config version metadata remains explicit") {
    val entry = new ConfBuilder("spark.rapids.test.unknown", _ => ())
      .doc("test doc")
      .booleanConf
      .createWithDefault(false)

    assertResult(ConfVersionInfo.UNKNOWN_VERSION)(entry.versionInfo.sinceVersion)
  }

  test("native expressions opt-in config supports canonical and legacy keys") {
    assertResult("spark.cudf.sql.expression.native.enabled")(
      RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key)
    assertResult("spark.rapids.sql.expression.native.enabled")(
      RapidsConf.ENABLE_NATIVE_EXPRESSIONS.legacyKey)
    assert(!new RapidsConf(Map.empty[String, String]).isNativeExpressionsEnabled)

    assert(new RapidsConf(
      Map("spark.cudf.sql.expression.native.enabled" -> "true")).isNativeExpressionsEnabled)
    assert(new RapidsConf(
      Map("spark.rapids.sql.expression.native.enabled" -> "true")).isNativeExpressionsEnabled)

    val sqlConf = new SQLConf()
    assert(!RapidsConf.ENABLE_NATIVE_EXPRESSIONS.get(sqlConf))
    sqlConf.setConfString("spark.rapids.sql.expression.native.enabled", "true")
    assert(RapidsConf.ENABLE_NATIVE_EXPRESSIONS.get(sqlConf))
    sqlConf.setConfString("spark.cudf.sql.expression.native.enabled", "false")
    assert(!RapidsConf.ENABLE_NATIVE_EXPRESSIONS.get(sqlConf))
  }

  test("multi-field Variant call limit has a default, reads byte units and rejects negatives") {
    val entry = RapidsConf.VARIANT_MULTI_FIELD_MAX_EXTRA_BYTES_PER_CALL
    val canonical = "spark.cudf.sql.variant.multiField.maxExtraBytesPerCall"
    val legacy = "spark.rapids.sql.variant.multiField.maxExtraBytesPerCall"
    assertResult(canonical)(entry.key)
    assertResult(legacy)(entry.legacyKey)
    def limit(settings: (String, String)*): Long = {
      val conf = new SQLConf()
      settings.foreach { case (key, value) => conf.setConfString(key, value) }
      entry.get(conf)
    }
    assertResult(256L * 1024 * 1024)(limit())
    Seq(canonical, legacy).foreach { key =>
      withClue(key) {
        Seq("0" -> 0L, "1000" -> 1000L, "64k" -> 64L * 1024, "3m" -> 3L * 1024 * 1024,
          "8g" -> 8L * 1024 * 1024 * 1024).foreach { case (value, bytes) =>
          withClue(value)(assertResult(bytes)(limit(key -> value)))
        }
        Seq("-1", "-1m").foreach { value =>
          withClue(value) {
            val error = intercept[IllegalArgumentException](limit(key -> value))
            assert(error.getMessage.contains("must not be negative"))
          }
        }
      }
    }
    assertResult(1L)(limit(canonical -> "1", legacy -> "2"))
  }
}
