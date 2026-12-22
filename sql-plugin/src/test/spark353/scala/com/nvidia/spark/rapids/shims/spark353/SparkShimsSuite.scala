/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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
{"spark":["353"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims.spark353

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.shims.SparkShimImpl
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.{Acosh, Asinh, Literal}

class SparkShimsSuite extends AnyFunSuite with FQSuiteName {
  test("spark shims version") {
    assert(ShimLoader.getShimVersion === SparkShimVersion(3, 5, 3))
  }

  test("shuffle manager class") {
    assert(ShimLoader.getRapidsShuffleManagerClass ===
      classOf[com.nvidia.spark.rapids.spark353.RapidsShuffleManager].getCanonicalName)
  }

  test("override only the hyperbolic functions with stable large-input results") {
    val rules = SparkShimImpl.getExprs
    val acosh = Acosh(Literal(Double.MaxValue)).eval().asInstanceOf[Double]
    val asinh = Asinh(Literal(-1e12)).eval().asInstanceOf[Double]
    assert(rules.contains(classOf[Acosh]) == java.lang.Double.isFinite(acosh))
    assert(rules.contains(classOf[Asinh]) == java.lang.Double.isFinite(asinh))
  }
}
