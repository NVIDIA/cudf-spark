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
    val expr = JsonToStructs(schema, options, Literal("{}"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    val reasons = meta.explain(all = true)
    assert(meta.canThisBeReplaced == !expectFallback,
      s"expected fallback=$expectFallback but meta says canThisBeReplaced=${meta
          .canThisBeReplaced}; reasons: $reasons")
    if (expectFallback) {
      assert(reasons.contains("maxNumLen"),
        s"fallback reason should mention maxNumLen but was: $reasons")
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

  test("whitespace-padded maxNumLen value is trimmed before comparison") {
    checkFallback(mapStringSchema, Map("maxNumLen" -> " 1000 "), expectFallback = false)
    checkFallback(mapStringSchema, Map("maxNumLen" -> " 2 "), expectFallback = true)
  }

  test("maxNumLen does not gate the struct schema") {
    // The struct path reads cuDF JSON rows without the map renderer's digit cap, so the option
    // must not decide GPU eligibility there.
    val expr = JsonToStructs(structSchema, Map("maxNumLen" -> "2"), Literal("{}"))
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    assert(!meta.explain(all = true).contains("maxNumLen"),
      s"struct path must not be tagged for maxNumLen: ${meta.explain(all = true)}")
  }
}
