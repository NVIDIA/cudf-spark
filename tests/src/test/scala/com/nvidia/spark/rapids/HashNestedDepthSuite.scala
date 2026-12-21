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

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, Expression, HiveHash, XxHash64}
import org.apache.spark.sql.rapids.XxHash64Utils
import org.apache.spark.sql.types._

/**
 * The plugin's nesting depth checks for GPU hashing must accept structs with no fields, as the
 * native checks in spark-rapids-jni do (https://github.com/NVIDIA/cudf-spark/issues/17479).
 */
class HashNestedDepthSuite extends AnyFunSuite {
  private val emptyStruct = StructType(Nil)

  test("xxhash64 stack depth counts a struct with no fields as 1") {
    assertResult(1)(XxHash64Utils.computeMaxStackSize(emptyStruct))
    assertResult(2)(XxHash64Utils.computeMaxStackSize(ArrayType(emptyStruct)))
    assertResult(2)(XxHash64Utils.computeMaxStackSize(
      StructType(Seq(StructField("e", emptyStruct)))))
    assertResult(3)(XxHash64Utils.computeMaxStackSize(MapType(IntegerType, emptyStruct)))
  }

  private def assertRunsOnGpu(expr: Expression): Unit = {
    val meta = GpuOverrides.wrapExpr(expr, new RapidsConf(Map.empty[String, String]), None)
    meta.tagForGpu()
    assert(meta.canThisBeReplaced, meta.explain(all = true))
  }

  test("xxhash64 and hive hash of structs with no fields can run on the GPU") {
    Seq(emptyStruct,
      ArrayType(emptyStruct),
      StructType(Seq(StructField("a", IntegerType), StructField("e", emptyStruct)))
    ).foreach { dt =>
      val col = AttributeReference("c", dt)()
      assertRunsOnGpu(XxHash64(Seq(col), 42L))
      assertRunsOnGpu(HiveHash(Seq(col)))
    }
  }
}
