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
{"spark":["3510"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims.spark3510

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.shims.GpuTypeShims
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.types.{DayTimeIntervalType, YearMonthIntervalType}

class SparkShimsSuite extends AnyFunSuite with FQSuiteName {
  test("spark shims version") {
    assert(ShimLoader.getShimVersion === SparkShimVersion(3, 5, 10))
  }

  test("service provider matches only Spark 3.5.10") {
    val provider = new com.nvidia.spark.rapids.shims.spark3510.SparkShimServiceProvider
    assert(provider.matchesVersion("3.5.10"))
    Seq("3.5.1", "3.5.9", "3.5.11", "3.5.10-SNAPSHOT", "4.0.0").foreach { version =>
      assert(!provider.matchesVersion(version))
    }
  }

  test("shuffle manager class") {
    assert(ShimLoader.getRapidsShuffleManagerClass ===
      classOf[com.nvidia.spark.rapids.spark3510.RapidsShuffleManager].getCanonicalName)
  }

  test("common operator types exclude Variant and retain ANSI intervals") {
    val check = GpuTypeShims.additionalCommonOperatorSupportedTypes
    assert(!GpuTypeShims.supportsVariantType)
    assert(check.getSupportLevel(TypeEnum.VARIANT, TypeSig.VARIANT) === NotSupported)
    assert(check.isSupportedByPlugin(DayTimeIntervalType()))
    assert(check.isSupportedByPlugin(YearMonthIntervalType()))
  }

}
