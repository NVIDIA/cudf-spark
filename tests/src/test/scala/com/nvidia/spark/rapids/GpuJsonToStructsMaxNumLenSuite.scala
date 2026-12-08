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

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{JsonToStructs, Literal}
import org.apache.spark.sql.types.{ArrayType, MapType, StringType, StructField, StructType}

/**
 * Unit tests for the `maxNumLen` CPU-fallback routing of `GpuJsonToStructsMeta`.
 *
 * The GPU map renderer enforces only the fixed Spark default number-length cap (1000), so an
 * explicit `maxNumLen` from_json option other than that default must tag the map schemas to run
 * on the CPU. Spark releases before 3.5.0 ignore the option entirely, so no fallback is needed
 * there. These tests drive the real meta through `GpuOverrides.wrapExpr` and assert on the
 * `cannotBeReplacedReasons` produced by `tagForGpu`.
 */
class GpuJsonToStructsMaxNumLenSuite extends AnyFunSuite {

  private def mapStringSchema = MapType(StringType, StringType)
  private def mapArrayStringSchema = MapType(StringType, ArrayType(StringType))
  private val structSchema = StructType(StructField("a", StringType) :: Nil)

  /**
   * Wraps the check so each test spells out schema + options and reads back the tag outcome.
   */
  private def checkFallback(schema: MapType, options: Map[String, String],
      expectFallback: Boolean): Unit = {
    // The fallback tag is gated on Spark 3.5.0+: older releases ignore `maxNumLen` entirely, so
    // the meta never tags it there and fallback-expecting assertions would fail. Premerge runs
    // this module on 3.3/3.4 as well, so those assertions must cancel, not fail.
    if (expectFallback) {
      assume(VersionUtils.cmpSparkVersion(3, 5, 0) >= 0,
        "maxNumLen fallback requires Spark 3.5.0+; older Spark ignores the option")
    }
    // A timezone is required: the meta's timezone check runs before the maxNumLen tag, and
    // Spark's JsonToStructs defaults timeZoneId to None, whose `zoneId` read throws.
    val expr = JsonToStructs(schema, options, Literal("{}"), Some("UTC"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    val reasons = meta.explain(all = true)
    assert(meta.canThisBeReplaced == !expectFallback,
      s"expected fallback=$expectFallback but meta says canThisBeReplaced=${meta
          .canThisBeReplaced}; reasons: $reasons")
    if (expectFallback) {
      // Match the meta's specific fallback sentence: the explain output prints the wrapped
      // expression (whose options contain the key) before the meta's reasons, so matching on
      // the key itself false-matches both ways.
      assert(reasons.contains("only enforces the Spark default maxNumLen of 1000"),
        s"fallback reason should state the maxNumLen cap mismatch but was: $reasons")
    }
  }

  private def checkTagThrows(schema: MapType, options: Map[String, String]): Unit = {
    val expr = JsonToStructs(schema, options, Literal("{}"), Some("UTC"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    intercept[Exception] {
      meta.tagForGpu()
    }
  }

  test("explicit maxNumLen 2 on map schema falls back to CPU") {
    checkFallback(mapStringSchema, Map("maxNumLen" -> "2"), expectFallback = true)
  }

  test("explicit maxNumLen 1200 on map schema falls back to CPU") {
    checkFallback(mapStringSchema, Map("maxNumLen" -> "1200"), expectFallback = true)
  }

  test("explicit maxNumLen on nested array-of-string map schema falls back to CPU") {
    checkFallback(mapArrayStringSchema, Map("maxNumLen" -> "2"), expectFallback = true)
    checkFallback(mapArrayStringSchema, Map("maxNumLen" -> "1200"), expectFallback = true)
  }

  test("maxNumLen option key matching is case-insensitive") {
    checkFallback(mapStringSchema, Map("maxnumlen" -> "2"), expectFallback = true)
    checkFallback(mapStringSchema, Map("MAXNUMLEN" -> "1200"), expectFallback = true)
    checkFallback(mapStringSchema, Map("maxNumLen" -> "2"), expectFallback = true)
  }

  test("explicit default maxNumLen 1000 stays on GPU") {
    checkFallback(mapStringSchema, Map("maxNumLen" -> "1000"), expectFallback = false)
  }

  test("absent maxNumLen stays on GPU") {
    checkFallback(mapStringSchema, Map.empty[String, String], expectFallback = false)
  }

  test("invalid maxNumLen option values throw during tag on Spark 3.5+") {
    // Spark parses `maxNumLen` with an eager .toInt, so any non-integer value (including
    // whitespace-padded ones) throws inside the meta's tag instead of yielding a tag decision;
    // assert that validation, never normalize the invalid input away.
    assume(VersionUtils.cmpSparkVersion(3, 5, 0) >= 0,
      "maxNumLen validation requires Spark 3.5.0+; older Spark ignores the option")
    checkTagThrows(mapStringSchema, Map("maxNumLen" -> " 1000 "))
    checkTagThrows(mapStringSchema, Map("maxNumLen" -> " 2 "))
  }

  test("maxNumLen does not gate the struct schema") {
    // The struct path reads cuDF JSON rows without the map renderer's digit cap, so the option
    // must not decide GPU eligibility there. Assert on the specific fallback sentence, not the
    // option spelling: the explain output prints the wrapped expression (which carries the
    // option) before the meta's reasons, so text matching on the key false-matches either way.
    val expr = JsonToStructs(structSchema, Map("maxNumLen" -> "2"), Literal("{}"), Some("UTC"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    assert(!meta.explain(all = true).contains(
      "only enforces the Spark default maxNumLen of 1000"),
      s"struct path must not be tagged for maxNumLen: ${meta.explain(all = true)}")
  }
}
