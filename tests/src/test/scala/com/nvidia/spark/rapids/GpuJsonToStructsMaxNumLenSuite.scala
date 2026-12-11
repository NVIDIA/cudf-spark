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

import scala.collection.immutable.ListMap

import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{JsonToStructs, Literal}
import org.apache.spark.sql.types.{ArrayType, MapType, StringType, StructField, StructType}

/**
 * Unit tests for `maxNumLen` CPU-fallback routing in `GpuJsonToStructsMeta`.
 *
 * The GPU map renderer enforces only the fixed Spark default number-length cap (1000), so on
 * Spark 3.5.0+ any explicit non-default `maxNumLen` must tag map schemas to run on CPU. Older
 * Spark releases ignore the option, so no fallback is tagged there. Each test drives the real
 * meta via `GpuOverrides.wrapExpr` and `tagForGpu`, asserting on `canThisBeReplaced` and the
 * fallback reasons printed by `explain(all = true)`.
 */
class GpuJsonToStructsMaxNumLenSuite extends AnyFunSuite {

  private def mapStringSchema = MapType(StringType, StringType)
  private def mapArrayStringSchema = MapType(StringType, ArrayType(StringType))
  private val structSchema = StructType(StructField("a", StringType) :: Nil)

  /**
   * Tags `JsonToStructs(schema, options, ...)` for GPU execution and verifies whether it falls
   * back due to the `maxNumLen` cap mismatch.
   */
  private def checkFallback(schema: MapType, options: Map[String, String],
      expectFallback: Boolean): Unit = {
    // Fallback is gated on Spark 3.5.0+ (older releases ignore `maxNumLen`). Cancel rather than
    // fail fallback-expecting checks when premerge runs this suite on Spark 3.3/3.4.
    if (expectFallback) {
      assume(VersionUtils.cmpSparkVersion(3, 5, 0) >= 0,
        "maxNumLen fallback requires Spark 3.5.0+; older Spark ignores the option")
    }
    // Explicit timezone required: `BaseExprMeta.tagSelfForGpu` runs `checkExprForTimezone` before
    // `tagExprForGpu`, and `JsonToStructs` defaults `timeZoneId` to `None`, whose `zoneId` throws.
    val expr = JsonToStructs(schema, options, Literal("{}"), Some("UTC"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    val reasons = meta.explain(all = true)
    assert(meta.canThisBeReplaced == !expectFallback,
      s"expected fallback=$expectFallback but meta says canThisBeReplaced=${meta
          .canThisBeReplaced}; reasons: $reasons")
    if (expectFallback) {
      // Match the specific fallback sentence, not the key name: `explain` prints the wrapped
      // expression (including its options map) before the reasons, so matching `maxNumLen` would
      // false-match even without this tag.
      assert(reasons.contains("only enforces the Spark default maxNumLen of 1000"),
        s"fallback reason should state the maxNumLen cap mismatch but was: $reasons")
    }
  }

  private def checkTagThrows(schema: MapType, options: Map[String, String]): Unit = {
    val expr = JsonToStructs(schema, options, Literal("{}"), Some("UTC"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    intercept[NumberFormatException] {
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
    checkFallback(mapStringSchema, Map("maxNumLen" -> "+1000"), expectFallback = false)
    checkFallback(mapStringSchema, Map("maxNumLen" -> "01000"), expectFallback = false)
  }

  test("duplicate case-variant maxNumLen keys use last value in iteration order") {
    checkFallback(mapStringSchema, ListMap("maxNumLen" -> "2", "maxnumlen" -> "1000"),
      expectFallback = false)
    checkFallback(mapStringSchema, ListMap("maxNumLen" -> "1000", "maxnumlen" -> "2"),
      expectFallback = true)
  }

  test("absent maxNumLen stays on GPU") {
    checkFallback(mapStringSchema, Map.empty[String, String], expectFallback = false)
  }

  test("invalid maxNumLen option values throw during tag on Spark 3.5+") {
    // Spark parses `maxNumLen` via eager `.toInt` inside `JSONOptionsInRead`, so non-integer,
    // whitespace-padded, or `null` values throw `NumberFormatException` during tagging rather than
    // being silently normalized or throwing `NullPointerException`.
    assume(VersionUtils.cmpSparkVersion(3, 5, 0) >= 0,
      "maxNumLen validation requires Spark 3.5.0+; older Spark ignores the option")
    checkTagThrows(mapStringSchema, Map("maxNumLen" -> " 1000 "))
    checkTagThrows(mapStringSchema, Map("maxNumLen" -> " 2 "))
    checkTagThrows(mapStringSchema, Map("maxNumLen" -> null))
  }

  test("maxNumLen does not gate the struct schema") {
    // Struct schemas read via cuDF JSON without the map renderer's digit cap, so `maxNumLen` must
    // not trigger the map fallback. Match the specific fallback sentence (not the key name)
    // because `explain` prints the wrapped expression's options map before the reasons.
    val expr = JsonToStructs(structSchema, Map("maxNumLen" -> "2"), Literal("{}"), Some("UTC"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    assert(!meta.explain(all = true).contains(
      "only enforces the Spark default maxNumLen of 1000"),
      s"struct path must not be tagged for maxNumLen: ${meta.explain(all = true)}")
  }
}
